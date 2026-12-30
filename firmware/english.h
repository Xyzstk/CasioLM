#define KEY_CASE 0x06
#define KEY_SYMBOLS 0x62
#define KEY_RUN 0x61
#define STATE_EDIT 0
#define STATE_READY 1
#define STATE_STOP 2
#define STATE_END 3
#define STATE_SIZE 4

u16 count,processed;
u16 generated_count;
u16 last_token;
u8 state,group,uppercase,output_start,resume_token;
u16 offset_text;
u16 output_size;
u8 transcript[256];
const char groups[][10]={
    "", ".,?!'-:;/", "abc", "def", "ghi",
    "jkl", "mno", "pqrs", "tuv", "wxyz",
    "\"#$%&()*+", "<=>@[\\]^_", "`{|}~"
};

static u8 digit_key(u8 key)
{
    if(key==0x64) return 0;
    if((key&15)<3 && key<0x30) return 1+(key>>4)+3*(key&15);
    return NONE;
}

void output_byte(u8 code)
{
    if(code!=10 && (code<32 || code>126)) code='?';
    transcript[(u8)(output_start+output_size)]=code;
    if(output_size==256) output_start++;
    else output_size++;
}

static void edit(void)
{
    reset_decoder();
    count=0;
    processed=0;
    generated_count=0;
    prompt_count=0;
    output_size=0;
    output_start=0;
    offset_text=0;
    group=0;
    resume_token=0;
    state=STATE_EDIT;
}

static void insert(u8 code)
{
    edit();
    if(uppercase && code>='a' && code<='z') code-=32;
    if(input_len<INPUT_MAX) input_text[input_len++]=code;
    input_text[input_len]=0;
    uppercase=0;
}

static void demo_prompt(void)
{
    const char *text;
    edit();
    input_len=0;
    uppercase=0;
    text=DEMO_PROMPT;
    while(*text && input_len<INPUT_MAX) input_text[input_len++]=*text++;
    input_text[input_len]=0;
}

static void heading(void)
{
    u8 row,col;
    label(0,1,MODEL_TITLE);
    if(adjusting) label(9,1,"SETUP");
    else if(help) label(9,1,"HELP");
    else if(running) label(9,1,"BUSY");
    else if(sampling) {
        small(9,1,'T');
        show_temperature(10,1,temperature);
    } else label(9,1,"TOP1");
    if(state==STATE_EDIT && !running) {
        if(uppercase) label(16,1,"ABC");
        else label(16,1,"abc");
        number(21,1,input_len);
    } else {
        label(16,1,"TOK");
        number(21,1,position>999 ? 999 : position);
    }
    for(row=0;row<9;row++)
        for(col=0;col<24;col++) LINE(row)[col]^=0xff;
}

static void screen_text(void)
{
    u16 index,first,last,size;
    u8 code,col,row;
    size=input_len+output_size;
    if(!size && !running) {
        label(0,13,"2 ABC  3 DEF  4 GHI");
        label(0,22,"5 JKL  6 MNO  7 PQRS");
        label(0,31,"8 TUV  9 WXYZ  0 SPACE");
        label(0,40,"1 PUNCT  . DEMO  / HELP");
    } else {
        last=size-offset_text;
        first=last>120 ? last-120 : 0;
        row=10;
        col=0;
        for(index=first;index<last;index++) {
            if(index<input_len) code=input_text[index];
            else code=transcript[(u8)(output_start+index-input_len)];
            small(col,row,code==10 ? 124 : code);
            col++;
            if(col==24) {
                col=0;
                row+=8;
            }
        }
        if(state==STATE_EDIT && !running && row<50 && input_len<INPUT_MAX) small(col,row,'_');
    }
}

static void footer(void)
{
    u8 index,code;
    if(running) {
        label(0,49,"TOKENS");
        number(7,49,processed);
        small(10,49,'/');
        number(11,49,prompt_count);
        label(15,49,"OUT");
        number(19,49,generated_count>999 ? 999 : generated_count);
        label(0,56,"HOLD AC TO STOP");
    } else if(group) {
        for(index=0;index<9 && groups[group][index];index++) {
            code=groups[group][index];
            if(uppercase && code>='a' && code<='z') code-=32;
            small(2*index,49,49+index);
            small(2*index,56,code);
        }
        small(20,49,'0');
        small(20,56,group>9 ? '0' : 48+group);
    } else if(state==STATE_SIZE) {
        label(0,49,"PROMPT TOO LONG");
        label(0,56,"DEL SHORTEN  AC RESET");
    } else if(state==STATE_END) {
        label(0,49,"END   EXE RETRY");
        label(0,56,"DEL EDIT   AC CLEAR");
    } else {
        if(state==STATE_STOP) label(0,49,"STOPPED   EXE RESUME");
        else label(0,49,"EXE NEXT  +8   X TEMP");
        if(state==STATE_EDIT) label(0,56,"SHIFT CASE  0 SPACE");
        else label(0,56,"UP/DN PAGE   DEL EDIT");
    }
}

static void render(void)
{
    clear_screen();
    heading();
    if(adjusting) {
        label(0,12,"TEMPERATURE");
        show_temperature(14,12,setting);
        label(0,21,"< > 0.05   UP/DN 0.25");
        label(0,30,". RESET TO 0.85");
        label(0,39,"SEED");
        if(seed_digits) number(6,39,seed_entry);
        else label(6,39,"KEEP");
        label(0,48,"0-999 SEED    DEL KEEP");
        label(0,56,"EXE APPLY    AC CANCEL");
    } else if(help) {
        label(0,12,"KEY THEN SLOT: 2 1 = a");
        label(0,21,"SHIFT UPPER  0 SPACE");
        label(0,30,"1 PUNCT    x10 SYM/0");
        label(0,39,"EXE ONE   + EIGHT");
        label(0,48,"X TEMP   - TOP1   . DEMO");
        label(0,56,"/ CLOSE   AC RESET/STOP");
    } else {
        screen_text();
        footer();
    }
    flush(0,63);
}

void progress(void)
{
    number(7,49,processed);
    flush(49,56);
}

static void generate(u8 amount)
{
    u16 next;
    interrupted=0;
    group=0;
    offset_text=0;
    if(state==STATE_END || state==STATE_SIZE) edit();
    if(state==STATE_EDIT) {
        encode_prompt();
        if(interrupted) {
            edit();
            return;
        }
        if(prompt_count>SESSION) {
            state=STATE_SIZE;
            return;
        }
        state=STATE_READY;
        count=prompt_count;
    }
    running=1;
    render();
    while(processed+1<prompt_count) {
        consume(prompt_ids[processed],1);
        processed++;
        progress();
        if(interrupted) {
            state=STATE_STOP;
            running=0;
            return;
        }
    }
    if(!generated_count) last_token=prompt_ids[prompt_count-1];
    state=STATE_READY;
    while(amount--) {
        next=decode_next(last_token,resume_token);
        resume_token=0;
        if(next==CANCELLED) {
            resume_token=1;
            state=STATE_STOP;
            break;
        }
        if(next==SESSION_END || is_stop(next)) {
            state=STATE_END;
            break;
        }
        processed=prompt_count;
        chosen=next;
        last_token=next;
        generated_count++;
        count++;
#if SUFFIX_COUNT
        if(generated_count==1) output_byte('>');
#endif
        show_piece(next);
        if(amount) render();
    }
    running=0;
}

static void setup_key(u8 key)
{
    i16 next;
    u8 value;
    next=setting;
    if(key==KEY_EXE || key==KEY_AC) {
        if(key==KEY_EXE) {
            temperature=setting;
            sampling=1;
            if(seed_digits) seed=seed_entry;
        }
        adjusting=0;
        return;
    }
    if(key==KEY_LEFT) next-=5;
    else if(key==KEY_RIGHT) next+=5;
    else if(key==KEY_UP) next+=25;
    else if(key==KEY_DOWN) next-=25;
    else if(key==KEY_DEMO) next=85;
    else if(key==KEY_DEL) {
        seed_digits=0;
        seed_entry=0;
    } else {
        value=digit_key(key);
        if(value==NONE) return;
        if(seed_digits==3) {
            seed_entry=0;
            seed_digits=0;
        }
        seed_entry=10*seed_entry+value;
        seed_digits++;
    }
    setting=(u8)(next<10 ? 10 : next>160 ? 160 : next);
}

static void dispatch(u8 key)
{
    u8 value;
    u16 size;
    if(adjusting) {
        setup_key(key);
        return;
    }
    if(key==KEY_HELP) {
        help=!help;
        return;
    }
    help=0;
    if(key==KEY_TEMP) {
        adjusting=1;
        setting=temperature;
        seed_entry=0;
        seed_digits=0;
        return;
    }
    if(key==KEY_AC || key==KEY_DEMO) {
        if(key==KEY_DEMO) demo_prompt();
        else {
            edit();
            input_len=0;
            uppercase=0;
            input_text[0]=0;
        }
        return;
    }
    if(key==KEY_DEL) {
        if(group) group=0;
        else if(state!=STATE_EDIT) edit();
        else if(input_len) input_text[--input_len]=0;
        return;
    }
    if(key==KEY_CASE || key==KEY_LEFT || key==KEY_RIGHT) {
        uppercase=!uppercase;
        return;
    }
    if(key==KEY_SYMBOLS) {
        if(group<10 || group==12) group=10;
        else group++;
        return;
    }
    if(key==KEY_UP || key==KEY_DOWN) {
        size=input_len+output_size;
        if(size>120) {
            if(key==KEY_UP) offset_text=offset_text+216<size ? offset_text+96 : size-120;
            else offset_text=offset_text>96 ? offset_text-96 : 0;
        }
        return;
    }
    if(key==KEY_MINUS) {
        sampling=!sampling;
        return;
    }
    if(key==KEY_EXE || key==KEY_PLUS || key==KEY_RUN) {
        if(!group) generate(key==KEY_PLUS ? 8 : key==KEY_RUN ? 32 : 1);
        return;
    }
    value=digit_key(key);
    if(value==NONE) return;
    if(group) {
        if(value==0) insert(group>9 ? '0' : 48+group);
        else if(groups[group][value-1]) insert(groups[group][value-1]);
    } else if(value==0) insert(' ');
    else group=value;
}

void main(void)
{
    u8 key;
    init_lcd();
    seed=1;
    temperature=DEFAULT_TEMP;
    sampling=1;
    input_len=0;
    edit();
    events=0;
    render();
    events++;
    for(;;) {
        key=wait_key();
        dispatch(key);
        render();
        events++;
    }
}
