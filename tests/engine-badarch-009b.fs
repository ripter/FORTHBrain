require ../forthbrain.fs
: .flag if 1 . else 0 . then ;
." BADARCH_REJECTED="
s" FB_BAD_MODEL" getenv 256 ' fb-open catch 0<> .flag cr
." LOADED_AFTER_BAD=" fb-loaded? .flag cr
." BADARCH_DONE" cr
bye
