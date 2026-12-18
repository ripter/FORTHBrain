\ Same single-request observation on versions before and after decimal-cell?.
\ Run after loading tools/server/api.fs and tests/test-paths.fs.
Create prior-stream 4 cells allot
: seed-stream-check ( -- ) ( F: -- )
  cfg-init s" smollm2" dup cfg-alias-len ! cfg-alias swap move
  fb-test-smollm2$ 128 fb-load api-apply-chat-template
  987 fb-seed rng-s prior-stream 4 cells move
  -1 s\" {\"model\":\"smollm2\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":3,\"seed\":123}" api-chat-json
  fb-last-token-count 3 <> abort" expected three samples"
  prior-stream 4 cells rng-s 4 cells compare 0= { same }
  ." explicit preserved stream: " same . cr
  fb-close same 0= abort" explicit seed perturbed stream" ;
seed-stream-check bye
