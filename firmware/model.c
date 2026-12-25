#include "daughter.h"
#include "tables.h"
#include "temperature.h"

u16 tokens[CONTEXT];
u16 count;
u16 processed;
u16 best_id;
u32 masses[VOCAB];
u32 total_mass;
volatile u8 stage;
volatile u8 events;
u32 seed;
u8 temperature;
u8 interrupted;

u16 cache[2][CONTEXT][32];
u16 vec_words[64];
u16 offsets[4];
u16 scratch_words[64];
u8 hidden[WIDTH];
u16 query_prev_words[64];
u16 query_here_words[64];
#define query_prev ((u8 *)query_prev_words)
#define query_here ((u8 *)query_here_words)
i16 residual[WIDTH];
i16 scores[CONTEXT];
u32 averages[WIDTH];
i16 logits[VOCAB];
#define VECTOR ((u8 *)vec_words)
#define SCRATCH ((u8 *)scratch_words)

extern i16 dotrow(u16 addr,u8 bank);
extern i16 score_dot(const u8 *query);
extern void add_scaled(u16 mass);
extern void load_history(const u16 *packed);
extern void load_input(u16 offset);

u8 clip_byte(i16 value)
{
    if (value < -127) return 1;
    if (value > 127) return 255;
    return (u8)(value+128);
}

static void prepare(const u8 *source)
{
    u16 part, index, sum;
    u8 *dest;
    dest=VECTOR;
    for (part=0;part<4;part++) {
        sum=0;
        for (index=0;index<32;index++) {
            sum += *source;
            *dest++ = *source++;
        }
        offsets[part]=(u16)(0u-(sum<<3));
    }
}

static void project(u8 matrix,u8 *target)
{
    u16 addr,index;
    u8 bank;
    bank=1+matrix/6;
    addr=(u16)(matrix%6)*10240u;
    for (index=0;index<WIDTH;index++) {
        target[index]=clip_byte(dotrow(addr,bank));
        addr+=80u;
    }
}

static void accumulate(u8 matrix)
{
    u16 addr,index;
    u8 bank;
    bank=1+matrix/6;
    addr=(u16)(matrix%6)*10240u;
    for (index=0;index<WIDTH;index++) {
        residual[index]+=dotrow(addr,bank);
        addr+=80u;
    }
}

static u16 isqrt32(u32 number)
{
    u32 root,bit;
    root=0;
    bit=0x40000000ul;
    while (bit>number) bit>>=2;
    while (bit!=0) {
        if (number>=root+bit) {
            number-=root+bit;
            root=(root>>1)+bit;
        } else root>>=1;
        bit>>=2;
    }
    return (u16)root;
}

static void normalize(void)
{
    u16 index,den;
    u32 sum;
    i32 gain;
    sum=537ul;
    for (index=0;index<WIDTH;index++)
        sum += (u32)((i32)residual[index]*residual[index]);
    den=isqrt32(sum);
    gain=(23726566ul+(den>>1))/den;
    for (index=0;index<WIDTH;index++)
        hidden[index]=clip_byte((i16)((gain*residual[index]+32768L)>>16));
}

static void save_history(u8 level,u16 place)
{
    u8 *dest;
    u16 index;
    dest=(u8 *)cache[level][place];
    for (index=0;index<WIDTH;index+=2)
        *dest++=encode_cache[hidden[index]] | (encode_cache[hidden[index+1]]<<4);
}

static void fetch(u8 level,u16 place,u16 current)
{
    u16 index;
    if (place==current) {
        for (index=0;index<WIDTH;index++) SCRATCH[index]=hidden[index];
    } else if (!level) {
        load_input(tokens[place]<<7);
    } else {
        load_history(cache[level-1][place]);
    }
}

static void attention_scores(u8 level,u16 current,u8 matrix,u8 head)
{
    u16 place;
    i16 previous;
    prepare(hidden);
    if (current) project(matrix,query_prev);
    project(matrix+1,query_here);
    previous=0;
    for (place=0;place<=current;place++) {
        fetch(level,place,current);
        scores[place] = previous + score_dot(query_here) + position[head*128u+current-place];
        if (place<current) previous=score_dot(query_prev);
    }
}

static u16 exponential(u16 delta)
{
    if (delta>=3072u) return 0;
    return exps[(delta+2u)>>2];
}

static void attention(u8 level,u16 current,u8 head)
{
    u8 matrix;
    u16 place,index,mass;
    i16 peak;
    u32 denominator;
    matrix=level*8+head*3;
    if (!current) prepare(hidden);
    else {
        attention_scores(level,current,matrix,head);
        peak=scores[0];
        for (place=1;place<=current;place++)
            if (peak<scores[place]) peak=scores[place];
        for (index=0;index<WIDTH;index++) averages[index]=0;
        denominator=0;
        for (place=0;place<=current;place++) {
            mass=exponential((u16)peak-(u16)scores[place]);
            if (mass) {
                denominator+=mass;
                fetch(level,place,current);
                add_scaled(mass);
            }
        }
        for (index=0;index<WIDTH;index++)
            SCRATCH[index]=(u8)((averages[index]+(denominator>>1))/denominator);
        prepare(SCRATCH);
    }
    accumulate(matrix+2);
}

static void feed_forward(u8 layer)
{
    u16 index,addr;
    u8 bank,matrix;
    i16 result;
    matrix=8*layer+6;
    normalize();
    prepare(hidden);
    bank=1+matrix/6;
    addr=(u16)(matrix%6)*10240u;
    for (index=0;index<WIDTH;index++) {
        result=dotrow(addr,bank);
        SCRATCH[index]=(result<=0) ? 128 : clip_byte(result);
        addr+=80u;
    }
    prepare(SCRATCH);
    accumulate(matrix+1);
    normalize();
}

void process_token(u16 place)
{
    u16 index,token;
    const u8 __far *embedding;
    u8 layer;
    i32 norm;
    token=tokens[place];
    norm=input_rms[token];
    embedding=BANK_BYTE(0x50000ul)+(token<<7);
    stage=1;
    for (index=0;index<WIDTH;index++) {
        hidden[index]=embedding[index];
        residual[index]=(i16)(((hidden[index]-128)*norm+256L)>>9);
    }
    for (layer=0;layer<2;layer++) {
        stage=2+layer*3;
        attention(layer,place,0);
        poll_stop();
        stage++;
        attention(layer,place,1);
        poll_stop();
        stage++;
        feed_forward(layer);
        poll_stop();
        save_history(layer,place);
    }
    processed=place+1;
    stage=8;
}

static u32 random32(void)
{
    u32 mixed;
    seed+=0x6d2b79f5ul;
    mixed=(seed^(seed>>15))*(seed|1ul);
    mixed^=mixed+(mixed^(mixed>>7))*(mixed|61ul);
    return mixed^(mixed>>14);
}

static u32 high_product(u32 draw,u32 bound)
{
    u32 middle,upper;
    middle=((draw&65535ul)*(bound&65535ul))>>16;
    middle+=(draw>>16)*(bound&65535ul);
    upper=middle>>16;
    middle=(middle&65535ul)+(draw&65535ul)*(bound>>16);
    return upper+(middle>>16)+(draw>>16)*(bound>>16);
}

static u32 log_mass(u32 value)
{
    u16 base,frac,slot;
    u32 exponent;
    exponent=15;
    while(value>65535ul) {
        value>>=1;
        exponent++;
    }
    base=(u16)value;
    while(base<32768u) {
        base<<=1;
        exponent--;
    }
    slot=(base>>7)-256u;
    frac=(base&127u)*(mantissa_log[slot+1]-mantissa_log[slot]);
    return (exponent<<12)+mantissa_log[slot]+((frac+64u)>>7);
}

static void temper(u32 largest)
{
    u16 index,shift;
    u32 peak,delta,weight;
    peak=log_mass(largest);
    total_mass=0;
    for(index=0;index<VOCAB;index++) {
        if(!masses[index]) continue;
        delta=peak-log_mass(masses[index]);
        delta=(delta*100ul+4u*temperature)/(8u*temperature);
        shift=(u16)(delta>>9);
        weight=fraction_exp[(u16)delta&511u];
        if(shift>20) weight=0;
        else if(shift) weight=(weight+(1ul<<(shift-1)))>>shift;
        masses[index]=weight;
        total_mass+=weight;
    }
}

static u16 draw_token(void)
{
    u16 index;
    u32 rank;
    rank=high_product(random32(),total_mass);
    for (index=0;index<VOCAB;index++) {
        if (rank<masses[index]) return index;
        rank-=masses[index];
    }
    return best_id;
}

u16 predict(u8 sample)
{
    u16 index,addr;
    u32 largest;
    i16 peak;
    while (processed<count) {
        progress();
        process_token(processed);
        if (interrupted) return 0xffff;
    }
    stage=9;
    attention_scores(2,count-1,16,2);
    stage=10;
    addr=0;
    peak=-32767;
    for (index=0;index<count;index++)
        if (scores[index]>peak && tokens[index]!=1) peak=scores[index];
    for (index=0;index<VOCAB;index++) {
        if (!(index&63)) poll_stop();
        logits[index]=dotrow(addr,4)+bias[index];
        if (logits[index]>peak && index!=1) peak=logits[index];
        addr+=80u;
    }
    if (interrupted) return 0xffff;
    for (index=0;index<VOCAB;index++)
        masses[index]=exponential((u16)peak-(u16)logits[index]);
    for (index=0;index<count;index++)
        masses[tokens[index]]+=exponential((u16)peak-(u16)scores[index]);
    masses[1]=0;
    total_mass=0;
    largest=0;
    best_id=0;
    for (index=0;index<VOCAB;index++) {
        total_mass+=masses[index];
        if (largest<masses[index]) {
            largest=masses[index];
            best_id=index;
        }
    }
    if(sample && temperature!=100) temper(largest);
    stage=11;
    return sample ? draw_token() : best_id;
}

void reset_model(void)
{
    count=1;
    processed=0;
    tokens[0]=0;
    best_id=0;
    total_mass=0;
    stage=0;
}

void append(u16 token)
{
    u16 place;
    if (count==CONTEXT) {
        for (place=0;place<64;place++) tokens[place]=tokens[place+64];
        count=64;
        processed=0;
    }
    tokens[count++]=token;
}

void undo(void)
{
    if (count>1) count--;
    if (processed>=count) processed=count-1;
}
