#include "decoder.h"
#include "pieces.h"

#define TOKEN_DATA ((const u16 __far *)0x10000ul)
#define LENGTHS (TOKEN_DATA+4u*BPE_COUNT)
#define PIECES (BANK_BYTE(0x10000ul+8ul*BPE_COUNT+2ul*(VOCAB+1)))

u16 prompt_ids[PROMPT_ROOM];
u16 prompt_count;
char input_text[INPUT_MAX+1];
u8 input_len;

#if BYTE_BPE
static u8 category(u8 code)
{
    if(code==' ') return 0;
    if((code>='a' && code<='z') || (code>='A' && code<='Z')) return 1;
    if(code>='0' && code<='9') return 2;
    return 3;
}

static u8 word_end(u8 start)
{
    u8 code,second,third,kind,place;
    place=start;
    code=input_text[place];
    if(code==39 && place+1<input_len) {
        second=input_text[place+1];
        if(second=='s' || second=='t' || second=='m' || second=='d') return start+2;
        if(place+2<input_len) {
            third=input_text[place+2];
            if(((second=='r' || second=='v') && third=='e') ||
               (second=='l' && third=='l')) return start+3;
        }
    }
    if(code==' ') {
        while(place<input_len && input_text[place]==' ') place++;
        if(place==input_len) return place;
        if(place>start+1) return place-1;
    }
    kind=category(input_text[place]);
    while(place<input_len && category(input_text[place])==kind) place++;
    return place;
}
#endif

#if BPE_COUNT
static u16 pair_index(u16 left,u16 right)
{
    u16 lower,upper,middle,first,second;
    const u16 __far *rule;
    lower=0;
    upper=BPE_COUNT;
    while(lower<upper) {
        middle=(lower+upper)>>1;
        rule=TOKEN_DATA+4u*middle;
        first=rule[0];
        second=rule[1];
        if(first==left && second==right) return middle;
        if(first<left || (first==left && second<right)) lower=middle+1;
        else upper=middle;
    }
    return 0xffffu;
}

static void merge(u16 start)
{
    const u16 __far *rule;
    u16 place,rank,candidate,chosen_token,where;
    while(start+1<prompt_count) {
        where=0xffffu;
        rank=0xffffu;
        chosen_token=0;
        for(place=start;place+1<prompt_count;place++) {
            candidate=pair_index(prompt_ids[place],prompt_ids[place+1]);
            if(candidate==0xffffu) continue;
            rule=TOKEN_DATA+4u*candidate;
            if(rule[3]<rank) {
                rank=rule[3];
                where=place;
                chosen_token=rule[2];
            }
        }
        if(where==0xffffu) break;
        prompt_ids[where]=chosen_token;
        prompt_count--;
        for(place=where+1;place<prompt_count;place++) prompt_ids[place]=prompt_ids[place+1];
        poll_stop();
        if(interrupted) return;
    }
}
#endif

void encode_prompt(void)
{
    u16 index;
#if ASCII_SP
    u8 pending_space;
#elif BYTE_BPE
    u8 stop;
    u16 start;
#endif
    prompt_count=0;
    for(index=0;index<PREFIX_COUNT;index++) prompt_ids[prompt_count++]=prefix_ids[index];
#if ASCII_SP
    pending_space=1;
    for(index=0;index<input_len;index++) {
        if(input_text[index]==' ') pending_space=1;
        else {
            if(pending_space) prompt_ids[prompt_count++]=ascii_ids[32];
            pending_space=0;
            prompt_ids[prompt_count++]=ascii_ids[(u8)input_text[index]];
        }
    }
    merge(PREFIX_COUNT);
#elif BYTE_BPE
    index=0;
    while(index<input_len) {
        stop=word_end((u8)index);
        start=prompt_count;
        while(index<stop) prompt_ids[prompt_count++]=ascii_ids[(u8)input_text[index++]];
#if BPE_COUNT
        merge(start);
#endif
    }
#else
    for(index=0;index<input_len;index++) prompt_ids[prompt_count++]=ascii_ids[(u8)input_text[index]];
#endif
#if SUFFIX_COUNT
    for(index=0;index<SUFFIX_COUNT;index++) prompt_ids[prompt_count++]=suffix_ids[index];
#endif
}

u8 is_stop(u16 token)
{
    u16 index;
    for(index=0;index<STOP_COUNT;index++)
        if(token==stops[index]) return 1;
    return 0;
}

void show_piece(u16 token)
{
    u16 start,end;
    start=LENGTHS[token];
    end=LENGTHS[token+1];
#if ASCII_SP
    if(position==1 && start<end && PIECES[start]==' ') start++;
#endif
    while(start<end) output_byte(PIECES[start++]);
}
