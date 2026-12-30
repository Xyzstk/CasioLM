#include "decoder.h"
#include "weights.h"

#define MATRIX_QUERY 1
#define MATRIX_KEY 2
#define MATRIX_VALUE 3
#define MATRIX_OUT 4
#if GELU_FFN
#define PROJECTIONS 6
#define MATRIX_UP 5
#define MATRIX_DOWN 6
#else
#define PROJECTIONS 7
#define MATRIX_GATE 5
#define MATRIX_UP 6
#define MATRIX_DOWN 7
#endif
#define ALIGNED_INPUT ((u8 *)linear_input)
#define FAR_WORD(bank,addr) (*(const u16 __far *)(((u32)(bank)<<16)|(u16)(addr)))
#define HISTORY_BYTES (KV_SIZE*CACHE_BITS/8)

u16 position;
u16 best_id;
u8 temperature;
u32 seed;
volatile u8 stage,events;
u8 interrupted;
i16 logits[VOCAB];
i16 residual[WIDTH];
i16 normalized[WIDTH];
i16 queries[WIDTH];
i16 keys[KV_SIZE],values[KV_SIZE];
i16 mixed[WIDTH];
#if !GELU_FFN
i16 gates[HIDDEN];
#endif
i16 expanded[HIDDEN];
u16 linear_input[MAX_IN/2];
i16 scores[CONTEXT];
u8 history[LAYERS][CONTEXT][2][HISTORY_BYTES+1];
u16 oldest;
u16 live;
u8 slot;
extern u32 dot8(u16 addr,u8 bank,u8 groups);
extern u32 dot4(u16 addr,u8 bank,u8 groups);
extern u32 dot3(u16 addr,u8 bank,u8 groups);
#include "draw.h"

static i16 saturate(i32 value)
{
    if(value>32767L) return 32767;
    if(value< -32767L) return -32767;
    return (i16)value;
}

static i32 rounded(i32 value,i16 shift)
{
    if(shift>0) return ((value>>(shift-1))+1L)>>1;
    if(!shift) return value;
    if(shift<=-15) return !value ? 0 : value>0 ? 32767L : -32767L;
    if(value>(32767L>>(-shift))) return 32767L;
    if(value< -(32767L>>(-shift))) return -32767L;
    return value*(1L<<(-shift));
}

static u16 square_root(u32 value)
{
    u32 root,bit;
    root=0;
    bit=0x40000000ul;
    while(bit>value) bit>>=2;
    while(bit!=0) {
        if(value>=root+bit) {
            value-=root+bit;
            root=(root>>1)+bit;
        } else root>>=1;
        bit>>=2;
    }
    return (u16)root;
}

static u8 down_shift(const i16 *source,u16 length,u16 limit)
{
    u16 peak,absolute;
    u8 shift;
    peak=0;
    while(length--) {
        absolute=*source<0 ? (u16)(-*source) : (u16)*source;
        if(peak<absolute) peak=absolute;
        source++;
    }
    shift=0;
    while(peak>limit) {
        limit<<=1;
        shift++;
    }
    return shift;
}

static void rms(u8 part)
{
    const i16 *coeff;
    u16 index,root;
    i32 value;
    u32 total;
    u8 shift;
    shift=down_shift(residual,WIDTH,4095);
    total=EPSILON_TERM>>(shift+shift);
    coeff=norm_values+(u16)part*WIDTH;
    for(index=0;index<WIDTH;index++) {
        value=rounded((i32)residual[index],shift);
        normalized[index]=(i16)value;
        total+=(u32)(value*value);
    }
    root=square_root(total);
    if(!root) root=1;
    for(index=0;index<WIDTH;index++) {
        value=(i32)normalized[index]*coeff[index]+(root>>1);
        if(value<0) value-=root-1u;
        normalized[index]=(i16)(value/(i32)root);
    }
}

static void matvec(u8 op,const i16 *source,i16 *dest,u8 in_bits,u8 out_bits,u8 add)
{
    u16 index,length,offset,stride,multiplier,rows;
    u8 bank,shift,bits,groups;
    i16 amount,weight_sum;
    i32 product,value,bias;
    u32 input_sum;
    length=columns[op];
    rows=row_count[op];
    shift=down_shift(source,length,127);
    input_sum=0;
    for(index=0;index<length;index++) {
        ALIGNED_INPUT[index]=(u8)(128+(i16)rounded((i32)source[index],shift));
        input_sum+=ALIGNED_INPUT[index];
    }
    bank=banks[op];
    offset=starts[op];
    bits=weight_bits[op];
    stride=strides[op];
    amount=(i16)fractions[op]+in_bits-shift-out_bits;
    groups=(u8)(length>>2);
    bias=(i32)(input_sum<<(bits-1));
    for(index=0;index<rows;index++) {
        weight_sum=(i16)FAR_WORD(bank,offset);
        multiplier=FAR_WORD(bank,offset+2);
        if(bits==3) product=(i32)dot3(offset+4,bank,groups);
        else if(bits==4) product=(i32)dot4(offset+4,bank,groups);
        else product=(i32)dot8(offset+4,bank,groups);
        product-=bias+(i32)weight_sum*128L;
        value=rounded(product*multiplier,amount);
        if(add) value+=dest[index];
        dest[index]=saturate(value);
        if(offset>65535u-stride) {
            offset=0;
            bank++;
        } else {
            offset+=stride;
            if(offset>65535u-stride+1u) {
                offset=0;
                bank++;
            }
        }
        if((index&127u)==127u) poll_stop();
    }
}

static void embed(u16 token)
{
    const u8 __far *source;
    u16 stride,offset,capacity,index,multiplier;
    u8 bank,packed,available;
    u16 bucket;
    i16 value,shift;
    bank=banks[0];
    offset=starts[0];
    stride=strides[0];
    capacity=(u16)((65536ul-offset)/stride);
    if(token>=capacity) {
        bank++;
        token-=capacity;
        offset=0;
        capacity=(u16)(65536ul/stride);
        while(token>=capacity) {
            bank++;
            token-=capacity;
        }
    }
    offset+=token*stride;
    multiplier=FAR_WORD(bank,offset+2);
    source=BANK_BYTE(((u32)bank<<16)|(offset+4));
    shift=fractions[0]-RES_BITS;
    packed=0;
    available=0;
    bucket=0;
    for(index=0;index<WIDTH;index++) {
        if(weight_bits[0]==3) {
            if(available<3) {
                bucket|=(u16)*source++<<available;
                available+=8;
            }
            value=(i16)(bucket&7)-4;
            bucket>>=3;
            available-=3;
        } else if(weight_bits[0]==4) {
            if(index&1) value=(packed>>4)-8;
            else {
                packed=*source++;
                value=(packed&15)-8;
            }
        } else value=(i16)*source++-128;
        residual[index]=saturate(rounded((i32)value*multiplier,shift));
    }
}

static void rotary(i16 *vector,u16 length)
{
    const i16 *low,*high;
    u16 pair,index;
    i32 real,imag,cosine,sine;
    low=angles+(position%16)*HEAD_SIZE;
    high=angles+(16+position/16)*HEAD_SIZE;
    for(pair=0;pair<HEAD_SIZE;pair+=2) {
        cosine=((i32)low[pair]*high[pair]-(i32)low[pair+1]*high[pair+1]+8192L)>>14;
        sine=((i32)low[pair]*high[pair+1]+(i32)low[pair+1]*high[pair]+8192L)>>14;
        for(index=pair;index<length;index+=HEAD_SIZE) {
            real=vector[index];
            imag=vector[index+1];
            vector[index]=saturate((real*cosine-imag*sine+8192L)>>14);
            vector[index+1]=saturate((real*sine+imag*cosine+8192L)>>14);
        }
    }
}

static void store_kv(const i16 *source,u8 *dest)
{
    u16 index;
    u8 shift;
    shift=down_shift(source,KV_SIZE,(1<<(CACHE_BITS-1))-1);
    *dest++=shift;
#if CACHE_BITS==8
    for(index=0;index<KV_SIZE;index++) *dest++=(u8)rounded((i32)source[index],shift);
#else
    for(index=0;index<KV_SIZE;index+=2) {
        *dest++=((u8)rounded((i32)source[index],shift)&15)|
                ((u8)rounded((i32)source[index+1],shift)<<4);
    }
#endif
}

static i16 cached(const u8 *source,u16 index)
{
#if CACHE_BITS==8
    return (i8)source[index];
#else
    u8 value;
    value=source[index>>1];
    value=(index&1) ? value>>4 : value&15;
    return (i16)(value^8)-8;
#endif
}

static u16 exp_mass(u32 gap)
{
    return gap>=3072ul ? 0 : exp_table[(u16)(gap+2)>>2];
}

static void attention(u8 layer,u8 head)
{
    const u8 *source;
    i16 peak;
    u16 place,addr,index,qbase,kbase,probability;
    i32 dot;
    u32 sum;
    i32 accum[HEAD_SIZE];
    qbase=(u16)head*HEAD_SIZE;
    kbase=(u16)(head/HEAD_GROUP)*HEAD_SIZE;
    peak=-32767;
    addr=oldest;
    for(place=0;place<live;place++) {
        source=history[layer][addr][0];
        dot=0;
        for(index=0;index<HEAD_SIZE;index++)
            dot+=(i32)queries[qbase+index]*cached(source+1,kbase+index);
        if(source[0]>8) dot*=1L<<(source[0]-8);
        else dot=rounded(dot,8-(i16)source[0]);
        if(dot>1048575L) scores[place]=32767;
        else if(dot< -1048575L) scores[place]=-32767;
        else scores[place]=saturate((dot*INV_SQRT_HEAD+512L)>>10);
        if(peak<scores[place]) peak=scores[place];
        if(++addr==CONTEXT) addr=0;
    }
    sum=0;
    for(place=0;place<live;place++) {
        scores[place]=(i16)exp_mass((u32)((u16)peak-(u16)scores[place]));
        sum+=(u16)scores[place];
    }
    for(index=0;index<HEAD_SIZE;index++) accum[index]=0;
    addr=oldest;
    for(place=0;place<live;place++) {
        probability=(u16)((((u32)scores[place]<<15)+(sum>>1))/sum);
        if(probability) {
            source=history[layer][addr][1];
            for(index=0;index<HEAD_SIZE;index++) {
                dot=(i32)cached(source+1,kbase+index)*(1L<<source[0]);
                accum[index]+=dot*probability;
            }
        }
        if(++addr==CONTEXT) addr=0;
    }
    for(index=0;index<HEAD_SIZE;index++)
        mixed[qbase+index]=saturate((accum[index]+16384L)>>15);
}

static void activate(void)
{
    u16 index,absolute,scale;
    i32 value;
    for(index=0;index<HIDDEN;index++) {
#if GELU_FFN
        value=expanded[index];
#else
        value=gates[index];
#endif
        absolute=(u16)(value<0 ? -value : value);
        scale=sigmoid[(absolute>=6144 ? 768 : (absolute+4u)>>3)];
        if(value<0) scale=32768u-scale;
        value=(value*scale+16384L)>>15;
#if GELU_FFN
        expanded[index]=(i16)value;
#else
        expanded[index]=saturate((value*expanded[index]+256L)>>9);
#endif
    }
}

void reset_decoder(void)
{
    position=0;
    live=0;
    oldest=0;
    stage=0;
}

void consume(u16 token)
{
    u8 layer,head,op,frac;
    if(live==CONTEXT) {
        slot=(u8)oldest;
        if(++oldest==CONTEXT) oldest=0;
    } else slot=(u8)live++;
    embed(token);
    for(layer=0;layer<LAYERS;layer++) {
        stage=1+layer*2;
        op=layer*PROJECTIONS;
        rms(layer*2);
        frac=norm_fraction[layer*2];
        matvec(op+MATRIX_QUERY,normalized,queries,frac,8,0);
        matvec(op+MATRIX_KEY,normalized,keys,frac,8,0);
        matvec(op+MATRIX_VALUE,normalized,values,frac,11,0);
        rotary(queries,WIDTH);
        rotary(keys,KV_SIZE);
        store_kv(keys,history[layer][slot][0]);
        store_kv(values,history[layer][slot][1]);
        for(head=0;head<HEADS;head++) attention(layer,head);
        matvec(op+MATRIX_OUT,mixed,residual,11,RES_BITS,1);
        stage++;
        rms(layer*2+1);
        frac=norm_fraction[layer*2+1];
#if !GELU_FFN
        matvec(op+MATRIX_GATE,normalized,gates,frac,9,0);
#endif
        matvec(op+MATRIX_UP,normalized,expanded,frac,9,0);
        activate();
        matvec(op+MATRIX_DOWN,expanded,residual,9,RES_BITS,1);
        poll_stop();
    }
    position++;
    stage=40;
}

u16 decode_next(u16 token,u8 resume)
{
    u16 index;
    u32 sum,rank,delta;
    i16 peak;
    if(!resume) {
        if(position>=SESSION) return SESSION_END;
        consume(token);
    }
    if(interrupted) return CANCELLED;
    rms(LAYERS*2);
    matvec(CLASSIFIER,normalized,logits,norm_fraction[LAYERS*2],8,0);
#if GELU_FFN
    for(index=0;index<VOCAB;index++) {
        if(logits[index]>7680) logits[index]=7680;
        if(logits[index]< -7680) logits[index]=-7680;
    }
#endif
    if(interrupted) return CANCELLED;
    for(index=0;index<IGNORED_COUNT;index++) logits[ignored_ids[index]]=-32768L;
    peak=-32768L;
    best_id=0;
    for(index=0;index<VOCAB;index++) {
        if(logits[index]>peak) {
            best_id=index;
            peak=logits[index];
        }
    }
    stage=41;
    if(!sampling) return best_id;
    sum=0;
    for(index=0;index<VOCAB;index++) {
        delta=(u32)((i32)peak-logits[index]);
        delta=(delta*100ul+(temperature>>1))/temperature;
        logits[index]=(i16)exp_mass(delta);
    }
    for(index=0;index<IGNORED_COUNT;index++) logits[ignored_ids[index]]=0;
    for(index=0;index<VOCAB;index++) sum+=(u16)logits[index];
    rank=high_product(random32(),sum);
    for(index=0;index<VOCAB;index++) {
        if(rank<(u16)logits[index]) return index;
        rank-=(u16)logits[index];
    }
    return best_id;
}
