#ifndef DAUGHTER_H
#define DAUGHTER_H
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef signed short i16;
typedef unsigned long u32;
typedef signed long i32;

#define WIDTH 128
#define CONTEXT 128
#define VOCAB 384
#define BANK_BYTE(addr) ((const u8 __far *)(addr))
#define SFR(addr) (*(volatile u8 *)(addr))
#define LCD_MODE SFR(0xf031)
#define LCD_BANK SFR(0xf037)
#define KO SFR(0xf046)
#define KI SFR(0xf040)

extern u16 tokens[CONTEXT];
extern u16 count;
extern u16 processed;
extern u16 best_id;
extern u32 masses[VOCAB];
extern u32 total_mass;
extern volatile u8 stage;
extern volatile u8 events;
extern u32 seed;
extern u8 temperature;
extern u8 interrupted;

void reset_model(void);
void append(u16 token);
void undo(void);
void process_token(u16 index);
u16 predict(u8 sample);
void progress(void);
void poll_stop(void);

#endif
