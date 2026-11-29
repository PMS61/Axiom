# RWKV input ablations on 34 validation users (frozen published weights). Waits for the fx_eval queue first.
cd /home/amal/fyp/Axiom
while pgrep -f "srsb.fx_eval" >/dev/null || pgrep -f run_dp.sh >/dev/null; do sleep 60; done
for ab in ids grades4to2 duration secs workload days state dow; do
  PYTHONPATH=. .venv/bin/python -u -m fsrs_benchmark.srsb.rwkv_re.batch --start 8001 --end 8100 --per_user --users 8052,8011,8040,8065,8078,8035,8039,8024,8055,8002,8077,8081,8041,8075,8084,8067,8021,8083,8007,8045,8072,8053,8026,8093,8086,8099,8073,8043,8096,8017,8031,8050,8090,8034 \
    --ablate $ab --mem_gb 9 --work data/rwkv_work --out results/srsb_rwkv/abl_$ab --extra_path $PWD/data/rwkv_extra \
    > results/srsb_rwkv/abl_$ab.log 2>&1
  echo "done $ab $(date +%T)" >> results/srsb_rwkv/ablations.log
done
