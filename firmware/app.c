#ifdef TINY_DECODER
#include "decoder.h"
#else
#include "daughter.h"
#endif
#include "font.h"
#ifdef TINY_DECODER
#include "ascii.h"
#endif

#define KEY_EXE 0x60
#define KEY_AC 0x42
#define KEY_DEL 0x32
#define KEY_PLUS 0x30
#define KEY_MINUS 0x40
#define KEY_DEMO 0x63
#define KEY_UP 0x37
#define KEY_DOWN 0x35
#define KEY_LEFT 0x26
#define KEY_RIGHT 0x46
#define KEY_HELP 0x41
#define KEY_TEMP 0x31
#define NONE 0xff

volatile u16 chosen;
u16 screen_words[63][12];
u16 entry;
u8 digits;
u8 sampling;
u8 adjusting;
u8 setting;
u8 seed_digits;
u16 seed_entry;
u8 scroll;
u8 help;
u8 running;
u8 remaining;
u8 info;
#define LINE(row) ((u8 *)screen_words[row])

#define TIMER_LIMIT (*(volatile u16 *)0xf020)
#define TIMER_COUNT (*(volatile u16 *)0xf022)
#define TIMER_DIV SFR(0xf024)
#define TIMER_RUN SFR(0xf025)
#define LCD_POWER SFR(0xf03d)
#define LCD_BIAS SFR(0xf033)

static void lcd_wait(u16 ticks)
{
    u32 guard;
    guard=(u32)ticks<<9;
    TIMER_RUN=0;
    TIMER_DIV=1;
    TIMER_LIMIT=0xffffu;
    TIMER_COUNT=0;
    TIMER_RUN=1;
    while (TIMER_COUNT<ticks && guard) guard--;
    TIMER_RUN=0;
    TIMER_LIMIT=0;
}

static void clear_lcd_banks(void)
{
    u8 bank,row,col;
    volatile u16 *dest;
    for(bank=0;bank<=4;bank+=4) {
        LCD_BANK=bank;
        for(row=0;row<64;row++) {
            dest=(volatile u16 *)(0xf800u+((u16)row<<5));
            for(col=0;col<12;col++) *dest++=0;
        }
    }
    LCD_BANK=0;
}

static void init_lcd(void)
{
    SFR(0xf041)=0;
    SFR(0xf042)=0;
    SFR(0xf044)=0;
    SFR(0xf045)=0;
    SFR(0xf047)=0;
    KO=0;
    SFR(0xf028)&=0xf7;
    LCD_POWER=7;
    lcd_wait(0x50);
    clear_lcd_banks();
    SFR(0xf030)=4;
    LCD_BIAS=7;
#ifdef HARDWARE_LCD_CLOCK
    SFR(0xf034)=9;
#endif
    SFR(0xf035)=0x17;
    SFR(0xf036)=1;
    SFR(0xf039)=0;
    LCD_MODE=0x17;
    SFR(0xf032)=18;
    lcd_wait(0x5c8);
    LCD_BIAS=3;
    LCD_MODE=0x55;
}

static u8 scan(void)
{
    u8 column,mask,rows,code;
    mask=1;
    for(column=0;column<7;column++) {
        KO=mask;
        __asm("nop");
        __asm("nop");
        rows=(u8)~KI;
        KO=0;
        if (rows) {
            code=column<<4;
            while (!(rows&1)) {
                code++;
                rows>>=1;
            }
            return code;
        }
        mask<<=1;
    }
    return NONE;
}

static u8 wait_key(void)
{
    u8 key,stable;
    stable=0;
    while(stable<30) {
        if(scan()==NONE) stable++;
        else stable=0;
    }
    key=NONE;
    stable=0;
    while(stable<24) {
        u8 value;
        value=scan();
        if(value!=NONE && key==value) stable++;
        else {
            stable=0;
            key=value;
        }
    }
    return key;
}

void poll_stop(void)
{
    KO=0x10;
    __asm("nop");
    __asm("nop");
    if (!(KI&4)) interrupted=1;
    KO=0;
}

static void clear_screen(void)
{
    u16 *dest;
    u16 amount;
    dest=screen_words[0];
    amount=756;
    while(amount--) *dest++=0;
}

static void flush(u8 start,u8 end)
{
    u8 bank,row,col;
    const u16 *source;
    volatile u16 *dest;
    for(bank=0;bank<=4;bank+=4) {
        LCD_BANK=bank;
        for(row=start;row<end;row++) {
            dest=(volatile u16 *)(0xf820u+((u16)row<<5));
            source=screen_words[row];
            for(col=0;col<12;col++) *dest++=*source++;
        }
    }
    LCD_BANK=0;
}

static void small(u8 col,u8 row,u8 symbol)
{
    u8 index;
    const u8 *shape;
#ifdef TINY_DECODER
    if(symbol<32 || symbol>126) symbol='?';
    if(symbol>=96) shape=lowercase[symbol-96];
    else if(symbol<48) shape=punctuation[symbol-32];
    else if(symbol>=58 && symbol<=64) shape=operators[symbol-58];
    else if(symbol>=91) shape=brackets[symbol-91];
    else shape=tiny[symbol-32];
#else
    shape=tiny[symbol-32];
#endif
    for(index=0;index<7;index++) LINE(row+index)[col]=shape[index];
}

static void label(u8 col,u8 row,const char *value)
{
    while(*value && col<24) small(col++,row,*value++);
}

static void number(u8 col,u8 row,u16 value)
{
    small(col,row,(u8)(48+value/100));
    small(col+1,row,(u8)(48+value/10%10));
    small(col+2,row,(u8)(48+value%10));
}

#ifndef TINY_DECODER
static void han(u8 col,u8 row,u16 token)
{
    u8 index;
    const u8 __far *shape;
    shape=BANK_BYTE(0x47800ul)+((u16)token<<5);
    for(index=0;index<16;index++) {
        LINE(row+index)[col]=*shape++;
        LINE(row+index)[col+1]=*shape++;
    }
}

#endif
static void show_temperature(u8 col,u8 row,u8 amount)
{
    small(col,row,48+amount/100);
    small(col+1,row,'.');
    small(col+2,row,48+(amount/10)%10);
    small(col+3,row,48+amount%10);
}

#ifdef TINY_DECODER
#include "english.h"
#else
static void heading(void)
{
    u8 row,col;
    label(0,1,"DAUGHTER");
    if (adjusting) label(10,1,"SETUP");
    else if (help) label(10,1,"KEYS");
    else if (running) label(10,1,"BUSY");
    else if (sampling) {
        small(10,1,'T');
        show_temperature(11,1,temperature);
    }
    else label(10,1,"TOP1");
    number(17,1,count);
    label(20,1,"/128");
    for(row=0;row<9;row++)
        for(col=0;col<24;col++) LINE(row)[col]^=0xff;
}

static void show_text(void)
{
    u16 first,index,last;
    u8 col,row;
    last=count-scroll;
    first=last>24 ? last-24 : 0;
    col=0;
    row=10;
    for(index=first;index<last;index++) {
        han(col,row,tokens[index]);
        col+=2;
        if (col==24) {
            col=0;
            row+=16;
        }
    }
    if(count==1 && !digits && !running) {
        label(3,15,"TYPE AN ID: 000-383");
        label(0,31,". MOON PROMPT   / HELP");
    }
    if (scroll) {
        label(0,46,"HISTORY    END AT");
        number(19,46,last);
        label(0,55,"UP/DOWN TO PAGE");
    } else if (digits) {
        label(0,46,"ID");
        number(3,46,entry);
        if(entry<384) {
            label(8,46,"EXE ADD");
            label(0,55,"DEL EDIT   < > PICK");
            han(21,46,entry);
        } else {
            label(8,46,"OUT OF RANGE");
            label(0,55,"USE 000-383    DEL EDIT");
        }
    } else if (running) {
        label(0,46,"THINKING");
        number(10,46,processed);
        small(13,46,'/');
        number(14,46,count);
        small(20,46,'+');
        small(21,46,48+remaining);
        label(0,55,"AC TO STOP");
    } else {
        if (info) {
            if (info==1) label(0,46,"ADDED");
            else if(info==2) label(0,46,"NEXT");
            else if(info==3) label(0,46,"STOP");
            else label(0,46,"LAST");
            number(6,46,tokens[count-1]);
            label(11,46,"EXE NEXT   +8");
        } else label(0,46,"EXE NEXT   + RUN EIGHT");
        label(0,55,"X TEMP  - MODE  DEL UNDO");
    }
    for(col=0;col<24;col++) LINE(43)[col]=0x88;
}

static void render(void)
{
    clear_screen();
    heading();
    if(adjusting) {
        label(0,12,"TEMPERATURE");
        show_temperature(14,12,setting);
        label(0,21,"< > 0.05    UP/DN 0.25");
        label(0,30,". RESET TO 0.85");
        label(0,39,"SEED");
        if(seed_digits) number(6,39,seed_entry);
        else label(6,39,"KEEP");
        label(0,48,"0-999 SEED    DEL KEEP");
        label(0,56,"EXE APPLY    AC CANCEL");
    } else if(help) {
        label(0,12,"0-383 THEN EXE TO ADD");
        label(0,21,"EXE NEXT    + NEXT 8");
        label(0,30,"X TEMP   - MODE   . DEMO");
        label(0,39,"DEL UNDO    AC RESET");
        label(0,48,"UP/DOWN PAGE   < > ID");
        label(0,56,"/ CLOSE     HOLD AC STOP");
    } else show_text();
    flush(0,63);
}

void progress(void)
{
    number(10,46,processed+1);
    flush(46,53);
}

static void generate(u8 amount)
{
    u16 token;
    interrupted=0;
    remaining=amount;
    running=1;
    scroll=0;
    while(remaining) {
        render();
        token=predict(sampling);
        if(interrupted) {
            info=3;
            break;
        }
        chosen=token;
        append(token);
        info=2;
        remaining--;
    }
    running=0;
    remaining=0;
}

static void clear_input(void)
{
    entry=0;
    digits=0;
}

static void dispatch(u8 key)
{
    u8 value;
    i16 next;
    if(adjusting) {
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
            if(key==0x64) value=0;
            else if((key&15)<3 && key<0x30) value=1+(key>>4)+3*(key&15);
            else return;
            if(seed_digits==3) {
                seed_entry=0;
                seed_digits=0;
            }
            seed_entry=10*seed_entry+value;
            seed_digits++;
        }
        setting=(u8)(next<10 ? 10 : next>160 ? 160 : next);
        return;
    }
    if(key==KEY_TEMP) {
        help=0;
        adjusting=1;
        setting=temperature;
        seed_entry=0;
        seed_digits=0;
        return;
    }
    if (key==KEY_HELP) {
        help=!help;
        return;
    }
    help=0;
    if (key==KEY_AC || key==KEY_DEMO) {
        reset_model();
        clear_input();
        scroll=0;
        info=0;
        if(key==KEY_DEMO) {
            append(50);
            append(95);
            append(9);
            append(15);
            info=1;
        }
        return;
    }
    if(key==KEY_UP || key==KEY_DOWN) {
        if(!digits && count>24) {
            if(key==KEY_UP) {
                if(scroll+48<count) scroll+=24;
                else scroll=(u8)(count-24);
            } else scroll=scroll>24 ? scroll-24 : 0;
        }
        return;
    }
    scroll=0;
    if(key==KEY_DEL) {
        if(digits) {
            digits--;
            entry/=10;
        } else {
            undo();
            info=count==1 ? 0 : 4;
        }
        return;
    }
    if(key==KEY_MINUS) {
        sampling=!sampling;
        return;
    }
    if(key==KEY_RIGHT || key==KEY_LEFT) {
        if(!digits) entry=tokens[count-1];
        if(key==KEY_RIGHT) entry=entry>=383 ? 0 : entry+1;
        else entry=entry==0 || entry>383 ? 383 : entry-1;
        digits=3;
        return;
    }
    if(key==KEY_EXE || key==KEY_PLUS) {
        if(digits) {
            if(entry>=384) return;
            if(entry!=0 || count!=1) append(entry);
            clear_input();
            info=1;
            if(key==KEY_EXE) return;
        }
        generate(key==KEY_PLUS ? 8 : 1);
        return;
    }
    if(key==0x64) value=0;
    else if((key&15)<3 && key<0x30) value=1+(key>>4)+3*(key&15);
    else return;
    if(digits==3) clear_input();
    entry=entry*10+value;
    digits++;
}

void main(void)
{
    u8 code;
    init_lcd();
    reset_model();
    seed=0;
    temperature=85;
    sampling=1;
    info=0;
    scroll=0;
    events=0;
    render();
    events++;
    for(;;) {
        code=wait_key();
        dispatch(code);
        render();
        events++;
    }
}
#endif
