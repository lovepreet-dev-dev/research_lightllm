# workq, idempotent: LoRA students, extra full-FT seeds, WiSE-FT over seeds, then analysis.
source scripts/exp/lib.sh
O=outputs/f06; mkdir -p $O/wise
K="--student-samples cache/e4c/student_samples.jsonl --kd-cache cache/e3/teacher,cache/e4c/teacher_on_student --kd-kind rkl --class-balanced 0.999"
agmmu() { [ -s $2 ] || python scripts/eval_agmmu.py $1 --out $2; }

# --- 1. LoRA student, 3 seeds ---
if [ ! -f $O/.lora_smoke_ok ]; then
  python scripts/train.py --model $STUDENT --lora --lr 1e-4 --limit 64 --max-steps 3 --batch-size 8 --grad-accum 1 --out ckpt/f06/lora_smoke
  python scripts/infer_vqa.py --model $STUDENT --adapter ckpt/f06/lora_smoke/adapter --limit 16 --out $O/lora_smoke.jsonl
  rm -rf ckpt/f06/lora_smoke $O/lora_smoke.jsonl*; touch $O/.lora_smoke_ok
fi
for s in 0 1 2; do
  ck=ckpt/f06/lora_s$s
  [ -f $ck/done.json ] || python scripts/train.py --model $STUDENT --lora --lr 1e-4 --epochs 2 --batch-size 8 --grad-accum 2 --seed $s --out $ck
  [ -s $O/lora_s$s.jsonl ] || { python scripts/infer_vqa.py --model $STUDENT --adapter $ck/adapter --batch-size 32 --out $O/lora_s$s.jsonl.tmp && mv $O/lora_s$s.jsonl.tmp $O/lora_s$s.jsonl; }
  agmmu "--model $STUDENT --adapter $ck/adapter" $O/lora_s${s}_agmmu.jsonl
done

# --- 2. full-FT students for seeds 1, 2 (seed 0 checkpoints already exist) ---
for s in 1 2; do
  student_run f06 sft_s$s  1 --seed $s
  student_run f06 ours_s$s 1 --seed $s $K
done

# --- 3. WiSE-FT over seeds (alpha = 1 is the fine-tuned model itself) ---
declare -A FT=([sft_s0]=ckpt/e4/sft_s0/model [ours_s0]=ckpt/e4c/gkd_rkl_cb_s0/model
               [sft_s1]=ckpt/f06/sft_s1/model [ours_s1]=ckpt/f06/ours_s1/model
               [sft_s2]=ckpt/f06/sft_s2/model [ours_s2]=ckpt/f06/ours_s2/model)
for m in sft_s1 ours_s1 sft_s2 ours_s2; do agmmu "--model ${FT[$m]}" $O/wise/${m}_a1_agmmu.jsonl; done
for m in sft_s0 ours_s0 sft_s1 ours_s1 sft_s2 ours_s2; do for a in 0.25 0.5 0.75; do
  n=${m}_a$a; ck=ckpt/f06/wise_$n
  if [ -s $O/wise/${n}_vqa.jsonl ] && [ -s $O/wise/${n}_agmmu.jsonl ]; then continue; fi
  if [[ $m == *_s0 ]]; then   # seed 0 was done in plan 05: reuse its outputs
    mm=${m%_s0}; cp outputs/f05/${mm}_a${a}_vqa.jsonl $O/wise/${n}_vqa.jsonl; cp outputs/f05/${mm}_a${a}_agmmu.jsonl $O/wise/${n}_agmmu.jsonl; continue
  fi
  [ -f $ck/model.safetensors ] || python future/05_wise_ft/interpolate.py --ft ${FT[$m]} --alpha $a --out $ck
  [ -s $O/wise/${n}_vqa.jsonl ] || { python scripts/infer_vqa.py --model $ck --batch-size 32 --out $O/wise/${n}_vqa.jsonl.tmp && mv $O/wise/${n}_vqa.jsonl.tmp $O/wise/${n}_vqa.jsonl; }
  agmmu "--model $ck" $O/wise/${n}_agmmu.jsonl
  rm -rf $ck
done; done
python future/06_robustness/analysis.py
