require ../forthbrain.fs
." ENGINE_LOAD_OK" cr
: .flag if 1 . else 0 . then ;
." FB_LOADED=" fb-loaded? .flag cr
." CLI_ABSENT=" s" cli-main" find-name 0<> 0= .flag cr
bye
