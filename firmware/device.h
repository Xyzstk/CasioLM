#ifndef DEVICE_H
#define DEVICE_H
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef signed short i16;
typedef unsigned long u32;
typedef signed long i32;
#define BANK_BYTE(addr) ((const u8 __far *)(addr))
#define SFR(addr) (*(volatile u8 *)(addr))
#define LCD_MODE SFR(0xf031)
#define LCD_BANK SFR(0xf037)
#define KO SFR(0xf046)
#define KI SFR(0xf040)
#endif
