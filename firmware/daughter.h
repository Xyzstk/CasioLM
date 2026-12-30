#ifndef DAUGHTER_H
#define DAUGHTER_H
#include "device.h"

#define WIDTH 128
#define CONTEXT 128
#define VOCAB 384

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
