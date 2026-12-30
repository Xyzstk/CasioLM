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
#define KEY_BYTES (KV_SIZE*CACHE_BITS/8)
#define VALUE_BYTES (KV_SIZE*VALUE_BITS/8)
#define RECORD_BYTES (KEY_BYTES+VALUE_BYTES+1)

u16 position;
u16 best_id;
u8 temperature;
u32 seed;
volatile u8 stage,events;
u8 interrupted;
i16 residual[WIDTH];
union {
    i16 predictions[VOCAB];
    i16 norm[WIDTH];
    struct {
        i16 vector[WIDTH];
        union {
            i16 kv[KV_SIZE];
            i16 mass[CONTEXT];
        } work;
    } attn;
    struct {
#if !GELU_FFN
        i16 gate[HIDDEN];
#endif
        i16 up[HIDDEN];
    } ffn;
} workspace;
#define logits workspace.predictions
#define normalized workspace.norm
#define queries workspace.attn.vector
#define kv_vector workspace.attn.work.kv
#define scores workspace.attn.work.mass
#define gates workspace.ffn.gate
#define expanded workspace.ffn.up
u16 linear_input[MAX_IN/2];
u32 input_sum;
#if VALUE_BANK
u8 first_keys[CONTEXT*(KEY_BYTES+1)];
u16 first_rows[CONTEXT];
extern void flash_mix(i32 *accum,u16 address);
#if LAYERS>1
u8 history[LAYERS-1][CONTEXT*RECORD_BYTES];
#endif
#else
u8 history[LAYERS][CONTEXT*RECORD_BYTES];
#endif
u16 oldest;
u16 live;
u8 slot;
extern u32 dot8(u16 addr,u8 bank,u8 groups);
extern u32 dot4(u16 addr,u8 bank,u8 groups);
extern u32 dot3(u16 addr,u8 bank,u8 groups);
extern u16 temperature_gap(u16 gap,u8 temp);
extern i32 key_dot(const i16 *query,const u8 *key);
extern void value_mix(i32 *accum,const u8 *value);
u16 mix_probability;
u8 mix_shift;
u32 denominator;
#if USE_BCD
extern void set_denominator(u32 divisor);
#else
#define set_denominator(divisor) (denominator=(divisor))
#endif
extern u16 quotient(u32 dividend);
#include "draw.h"

static i16 saturate(i32 value)
{
    if(value>32767L) return 32767;
    if(value< -32767L) return -32767;
    return (i16)value;
}

static i32 rounded(i32 value,i16 shift)
{
    if(shift>0) {
        if(shift>16) {
            value>>=16;
            shift-=16;
        }
        if(shift>8) {
            value>>=8;
            shift-=8;
        }
        return ((value>>(shift-1))+1L)>>1;
    }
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
    set_denominator((u32)root);
    for(index=0;index<WIDTH;index++) {
        value=(i32)normalized[index]*coeff[index]+(root>>1);
        if(value<0) normalized[index]=-(i16)quotient((u32)(-value)+root-1u);
        else normalized[index]=(i16)quotient((u32)value);
    }
}

static i16 align_value(i16 value,u8 shift)
{
    if(shift>8) {
        value>>=8;
        shift-=8;
    }
    if(shift) return ((value>>(shift-1))+1)>>1;
    return value;
}

static i16 prepare(const i16 *source,u16 length,u8 fraction)
{
    u16 index;
    u8 shift,code;
    shift=down_shift(source,length,127);
    input_sum=0;
    for(index=0;index<length;index++) {
        code=(u8)(128+align_value(source[index],shift));
        ALIGNED_INPUT[index]=code;
        input_sum+=code;
    }
    return (i16)fraction-shift;
}

static void matvec(u8 op,i16 *dest,i16 in_bits,u8 out_bits,u8 add)
{
    u16 index,length,offset,stride,multiplier,rows;
    u8 bank,bits,groups;
    i16 amount,weight_sum;
    i32 product,value,bias;
    length=columns[op];
    rows=row_count[op];
    bank=banks[op];
    offset=starts[op];
    bits=weight_bits[op];
    stride=strides[op];
    amount=(i16)fractions[op]+in_bits-out_bits;
    groups=(u8)(length>>2);
    bias=(i32)input_sum<<(bits-1);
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

static void coefficients(i16 *rotation)
{
    const i16 *low,*high;
    u16 pair;
    low=angles+(position%16)*HEAD_SIZE;
    high=angles+(16+position/16)*HEAD_SIZE;
    for(pair=0;pair<HEAD_SIZE;pair+=2) {
        rotation[pair]=(i16)(((i32)low[pair]*high[pair]-(i32)low[pair+1]*high[pair+1]+8192L)>>14);
        rotation[pair+1]=(i16)(((i32)low[pair]*high[pair+1]+(i32)low[pair+1]*high[pair]+8192L)>>14);
    }
}

static void rotary(i16 *vector,u16 length,const i16 *rotation)
{
    u16 pair,index;
    i32 real,imag,cosine,sine;
    for(pair=0;pair<HEAD_SIZE;pair+=2) {
        cosine=rotation[pair];
        sine=rotation[pair+1];
        for(index=pair;index<length;index+=HEAD_SIZE) {
            real=vector[index];
            imag=vector[index+1];
            vector[index]=saturate((real*cosine-imag*sine+8192L)>>14);
            vector[index+1]=saturate((real*sine+imag*cosine+8192L)>>14);
        }
    }
}

static u8 store_kv(const i16 *source,u8 *dest,u8 bits)
{
    u16 index;
    u8 shift;
    shift=down_shift(source,KV_SIZE,bits==8 ? 127u : 7u);
    if(bits==8) {
        for(index=0;index<KV_SIZE;index++) *dest++=(u8)align_value(source[index],shift);
    } else for(index=0;index<KV_SIZE;index+=2) {
        *dest++=((u8)align_value(source[index],shift)&15)|
                ((u8)align_value(source[index+1],shift)<<4);
    }
    return shift;
}

static u16 exp_mass(u32 gap)
{
    return gap>=3072ul ? 0 : exp_table[(u16)(gap+2)>>2];
}

static void attention(const u8 *base,u8 head,u16 stride)
{
    const u8 *source,*start,*end;
#if VALUE_BANK
    const u16 *row;
#endif
    i16 *query;
    u8 shift;
    i16 peak;
    u16 place,index,kbase,vbase;
    i32 dot;
    u32 sum;
    i32 accum[HEAD_SIZE];
    query=queries+(u16)head*HEAD_SIZE;
    kbase=1+(u16)(head/HEAD_GROUP)*(HEAD_SIZE*CACHE_BITS/8);
    vbase=1+(u16)(head/HEAD_GROUP)*(HEAD_SIZE*VALUE_BITS/8);
    peak=-32767;
    start=base+oldest*stride;
    end=base+CONTEXT*stride;
    source=start;
    for(place=0;place<live;place++) {
        shift=source[0]&15;
        dot=key_dot(query,source+kbase);
        if(shift>8) dot*=1L<<(shift-8);
        else dot=rounded(dot,8-(i16)shift);
        if(dot>1048575L) scores[place]=32767;
        else if(dot< -1048575L) scores[place]=-32767;
        else scores[place]=saturate((dot*INV_SQRT_HEAD+512L)>>10);
        if(peak<scores[place]) peak=scores[place];
        source+=stride;
        if(source==end) source=base;
    }
    sum=0;
    for(place=0;place<live;place++) {
        scores[place]=(i16)exp_mass((u32)((u16)peak-(u16)scores[place]));
        sum+=(u16)scores[place];
    }
    for(index=0;index<HEAD_SIZE;index++) accum[index]=0;
    source=start;
#if VALUE_BANK
    row=first_rows+oldest;
#endif
    set_denominator(sum);
    for(place=0;place<live;place++) {
        mix_probability=scores[place] ? quotient(((u32)scores[place]<<15)+(sum>>1)) : 0;
        if(mix_probability) {
            mix_shift=source[0]>>4;
#if VALUE_BANK
            if(stride==KEY_BYTES+1) flash_mix(accum,*row+vbase);
            else
#endif
                value_mix(accum,source+KEY_BYTES+vbase);
        }
#if VALUE_BANK
        if(++row==first_rows+CONTEXT) row=first_rows;
#endif
        source+=stride;
        if(source==end) source=base;
    }
    for(index=0;index<HEAD_SIZE;index++)
        query[index]=saturate((accum[index]+16384L)>>15);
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

void consume(u16 token,u8 prefill)
{
    u8 layer,head,op,skip;
    u8 *record,*base;
    u16 stride;
    i16 frac;
    i16 rotation[HEAD_SIZE];
    if(live==CONTEXT) {
        slot=(u8)oldest;
        if(++oldest==CONTEXT) oldest=0;
    } else slot=(u8)live++;
    embed(token);
    coefficients(rotation);
    for(layer=0;layer<LAYERS;layer++) {
        stage=1+layer*2;
        op=layer*PROJECTIONS;
        rms(layer*2);
        frac=prepare(normalized,WIDTH,norm_fraction[layer*2]);
        skip=prefill && layer==LAYERS-1;
#if VALUE_BANK
#if LAYERS>1
        if(layer) {
            base=history[layer-1];
            stride=RECORD_BYTES;
        } else
#endif
        {
            base=first_keys;
            stride=KEY_BYTES+1;
        }
#else
        base=history[layer];
        stride=RECORD_BYTES;
#endif
        record=base+(u16)slot*stride;
        if(!skip) matvec(op+MATRIX_QUERY,queries,frac,8,0);
        matvec(op+MATRIX_KEY,kv_vector,frac,8,0);
        rotary(kv_vector,KV_SIZE,rotation);
        record[0]=store_kv(kv_vector,record+1,CACHE_BITS);
#if VALUE_BANK
        if(!layer) {
            first_rows[slot]=VALUE_BASE+token*(VALUE_BYTES+1);
            record[0]|=*BANK_BYTE(((u32)VALUE_BANK<<16)|first_rows[slot])<<4;
        } else
#endif
        {
            matvec(op+MATRIX_VALUE,kv_vector,frac,11,0);
            record[0]|=store_kv(kv_vector,record+1+KEY_BYTES,VALUE_BITS)<<4;
        }
        if(skip) break;
        rotary(queries,WIDTH,rotation);
        for(head=0;head<HEADS;head++) attention(base,head,stride);
        frac=prepare(queries,WIDTH,11);
        matvec(op+MATRIX_OUT,residual,frac,RES_BITS,1);
        stage++;
        rms(layer*2+1);
        frac=prepare(normalized,WIDTH,norm_fraction[layer*2+1]);
#if !GELU_FFN
        matvec(op+MATRIX_GATE,gates,frac,9,0);
#endif
        matvec(op+MATRIX_UP,expanded,frac,9,0);
        activate();
        frac=prepare(expanded,HIDDEN,9);
        matvec(op+MATRIX_DOWN,residual,frac,RES_BITS,1);
        poll_stop();
    }
    position++;
    stage=40;
}

u16 decode_next(u16 token,u8 resume)
{
    u16 index;
    u32 sum,rank;
    u16 delta;
    i16 peak;
    if(!resume) {
        if(position>=SESSION) return SESSION_END;
        consume(token,0);
    }
    if(interrupted) return CANCELLED;
    rms(LAYERS*2);
    matvec(CLASSIFIER,logits,prepare(normalized,WIDTH,norm_fraction[LAYERS*2]),8,0);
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
        delta=temperature_gap((u16)peak-(u16)logits[index],temperature);
        logits[index]=(i16)exp_mass((u32)delta);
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
