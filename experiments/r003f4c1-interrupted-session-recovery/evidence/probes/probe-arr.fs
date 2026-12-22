: u32-arr! ( arr idx val -- ) swap 4 * + l! ;
create buf 64 allot  buf 64 0 fill
0 buf 2 99 u32-arr!
." offset-8=" buf 8 + l@ . cr
." offset-0=" buf @ . cr
