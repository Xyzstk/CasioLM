type(ML620909)
model large, near
romwindow 0,08fffh
extrn data near:_vec_words
extrn data near:_offsets
extrn data near:_scratch_words
extrn data near:_averages
extrn table near:_decode_cache
public _dotrow
public _score_dot
public _add_scaled
public _load_history
public _load_input

pair_mul macro packedreg
    l er4,[er10]
    add er10,#2
    mov r6,packedreg
    and r6,#15
    mul er6,r4
    add er8,er6
    srl packedreg,#4
    mov r6,packedreg
    mul er6,r5
    add er8,er6
endm

dot_group macro displacement
    local positive_dot
    l er8,near _offsets+displacement
    rept 4
        l xr0,DSR:[ea+]
        pair_mul r0
        pair_mul r1
        pair_mul r2
        pair_mul r3
    endm
    l xr0,DSR:[ea+]
    add er8,er0
    tb r9.7
    beq positive_dot
    sub r14,r2
    subc r15,r3
positive_dot:
    mov r0,r9
    mul er0,r3
    add er14,er0
    mov r0,r8
    mul er0,r2
    add er12,er0
    addc r14,#0
    addc r15,#0
    mov r0,r9
    mul er0,r2
    add r13,r0
    addc r14,r1
    addc r15,#0
    mov r0,r8
    mul er0,r3
    add r13,r0
    addc r14,r1
    addc r15,#0
endm

kernels segment code #0
rseg kernels
_dotrow:
    push xr4
    push qr8
    lea [er0]
    st r2,DSR
    mov r10,#byte1 offset _vec_words
    mov r11,#byte2 offset _vec_words
    mov er12,#0
    mov r13,#080h
    mov er14,#0
    dot_group 0
    dot_group 2
    dot_group 4
    dot_group 6
    mov er0,er14
    pop qr8
    pop xr4
    rt

score_mul macro qbyte,hbyte
    add r14,qbyte
    addc r15,#0
    add r14,hbyte
    addc r15,#0
    mov r6,hbyte
    mul er6,qbyte
    add er8,er6
    addc r10,#0
endm

_score_dot:
    push xr4
    push qr8
    lea [er0]
    mov r12,#byte1 offset _scratch_words
    mov r13,#byte2 offset _scratch_words
    mov er8,#32
    mov r10,#0
    mov r11,#16
    mov er14,#0
score_loop:
    rept 4
        l er0,[ea+]
        l er4,[er12]
        add er12,#2
        score_mul r0,r4
        score_mul r1,r5
    endm
    add r11,#-1
    bne score_loop
    srlc r8,#6
    srlc r9,#6
    add er14,er14
    sub r8,r14
    subc r9,r15
    xor r9,#080h
    mov er0,er8
    pop qr8
    pop xr4
    rt

weighted macro activation
    l xr4,[ea]
    mov r8,activation
    mul er8,r0
    add er4,er8
    addc r6,#0
    addc r7,#0
    mov r8,activation
    mul er8,r1
    add r5,r8
    addc r6,r9
    addc r7,#0
    st xr4,[ea+]
endm

_add_scaled:
    push xr4
    push qr8
    lea offset _averages
    mov r12,#byte1 offset _scratch_words
    mov r13,#byte2 offset _scratch_words
    mov r11,#16
average_loop:
    rept 4
        l er2,[er12]
        add er12,#2
        weighted r2
        weighted r3
    endm
    add r11,#-1
    bne average_loop
    pop qr8
    pop xr4
    rt

_load_history:
    push xr4
    lea [er0]
    mov r4,#byte1 offset _scratch_words
    mov r5,#byte2 offset _scratch_words
    mov r6,#8
history_loop:
    rept 8
        l r2,[ea+]
        mov r3,#0
        add er2,er2
        l er2,near _decode_cache[er2]
        st er2,[er4]
        add er4,#2
    endm
    add r6,#-1
    bne history_loop
    pop xr4
    rt

_load_input:
    push xr4
    push er8
    push er12
    lea [er0]
    mov r12,#byte1 offset _scratch_words
    mov r13,#byte2 offset _scratch_words
    mov r8,#16
lookup_loop:
    l qr0,5:[ea+]
    st er0,[er12]
    st er2,2[bp]
    st er4,4[bp]
    st er6,6[bp]
    add er12,#8
    add r8,#-1
    bne lookup_loop
    pop er12
    pop er8
    pop xr4
    rt
end
