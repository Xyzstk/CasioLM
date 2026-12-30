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
