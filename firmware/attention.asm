type(ML620909)
model large, near
romwindow 0,08fffh
extrn data near:_mix_shift
extrn data near:_mix_probability
public _key_dot
public _value_mix

cache_byte macro high,flash,packed
    if flash
        l r2,VALUE_DSR:[er12]
    else
        l r2,[er12]
    endif
    if packed
        if high
            sra r2,#4
            add er12,#1
        else
            sll r2,#4
            sra r2,#4
        endif
    else
        add er12,#1
    endif
endm

signed_product macro signed_input
    local positive_word,positive_byte
    mov r4,r0
    mul er4,r2
    mov r6,r1
    mul er6,r2
    add r5,r6
    addc r7,#0
    mov r6,r7
    mov r7,#0
    if signed_input
        tb r1.7
        beq positive_word
        extbw er2
        sub r6,r2
        subc r7,r3
positive_word:
    endif
    tb r2.7
    beq positive_byte
    mov r3,#0
    sub r5,r0
    subc r6,r1
    subc r7,r3
positive_byte:
endm

accumulate macro
    add er8,er4
    addc r10,r6
    addc r11,r7
endm

query_step macro high
    l er0,[ea+]
    cache_byte high,0,PACKED_KEY
    signed_product 1
    accumulate
endm

value_step macro high,flash
    local short_shift
    cache_byte high,flash,PACKED_VALUE
    signed_product 0
    tb r14.3
    beq short_shift
    mov r7,r6
    mov r6,r5
    mov r5,r4
    mov r4,#0
short_shift:
    sllc r7,r14
    sllc r6,r14
    sllc r5,r14
    sll r4,r14
    l xr8,[ea]
    accumulate
    st xr8,[ea+]
endm

attn_kernels segment code #0
rseg attn_kernels
_key_dot:
    push xr4
    push qr8
    lea [er0]
    mov er12,er2
    mov er8,#0
    mov er10,#0
    mov r15,#HEAD_PAIRS
dot_loop:
    query_step 0
    query_step 1
    add r15,#-1
    bne dot_loop
    mov er0,er8
    mov er2,er10
    pop qr8
    pop xr4
    rt

mix_body macro flash
    local mix_loop
    push xr4
    push qr8
    lea [er0]
    mov er12,er2
    l er0,near _mix_probability
    l r14,near _mix_shift
    mov r15,#HEAD_PAIRS
mix_loop:
    value_step 0,flash
    value_step 1,flash
    add r15,#-1
    bne mix_loop
    pop qr8
    pop xr4
    rt
endm

_value_mix:
    mix_body 0
if VALUE_DSR
    public _flash_mix
_flash_mix:
    mix_body 1
endif
end
