#ifndef DECODER_H
#define DECODER_H
#include "device.h"
#include "profile.h"

#define PROMPT_ROOM (INPUT_MAX+34)
#define TEMP_MIN 10
#define TEMP_MAX 160
#define SESSION_END 0xfffeu
#define CANCELLED 0xffffu
extern u16 prompt_ids[PROMPT_ROOM];
extern u16 prompt_count;
extern u16 position;
extern u16 best_id;
extern u8 temperature;
extern u32 seed;
extern volatile u8 stage;
extern volatile u8 events;
extern u8 interrupted;
extern char input_text[INPUT_MAX+1];
extern u8 input_len;
extern u8 sampling;
void poll_stop(void);
void progress(void);
void reset_decoder(void);
void encode_prompt(void);
void show_piece(u16 token);
u8 is_stop(u16 token);
void output_byte(u8 code);
u16 decode_next(u16 token,u8 resume);
void consume(u16 token,u8 prefill);
#endif
