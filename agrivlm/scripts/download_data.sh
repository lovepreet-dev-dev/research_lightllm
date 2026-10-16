#!/usr/bin/env bash
# Download and unpack the Agri-LLaVA data we use (~1.3 GB of images).
# The 59 GB feature-alignment set is NOT downloaded: InternVL2.5-1B is already image-aligned.
#
#   bash scripts/download_data.sh            # into data/raw
#
# Needs: huggingface_hub (pip install -U huggingface_hub) and one RAR extractor:
# unrar, unar, 7z or bsdtar. On the HPC run this inside a CPU job if the login node
# forbids downloads. Licence: CC-BY-NC-4.0 (non-commercial research use).
set -euo pipefail

RAW="${1:-data/raw}"
mkdir -p "$RAW/vqa_bench" "$RAW/instruct" "$RAW/chatbot"

if command -v hf >/dev/null 2>&1; then DL=(hf download); else DL=(huggingface-cli download); fi

"${DL[@]}" --repo-type dataset Agri-LLaVA-Anonymous/Agri_LLaVA_VQA_Bench \
  --local-dir "$RAW/vqa_bench"
"${DL[@]}" --repo-type dataset Agri-LLaVA-Anonymous/Agricultural_pests_and_diseases_instruction_tuning_data \
  --local-dir "$RAW/instruct"
"${DL[@]}" --repo-type dataset Agri-LLaVA-Anonymous/Agri_LLaVA_Chatbot_Bench \
  --local-dir "$RAW/chatbot"

extract() {  # archive dir
  local archive="$1" dest="$2"
  [ -f "$archive" ] || { echo "missing $archive"; return 1; }
  mkdir -p "$dest"
  if command -v unrar >/dev/null 2>&1; then unrar x -o+ -idq "$archive" "$dest/"
  elif command -v unar >/dev/null 2>&1; then unar -q -f -o "$dest" "$archive"
  elif command -v 7z >/dev/null 2>&1; then 7z x -y -bd -o"$dest" "$archive" >/dev/null
  elif command -v bsdtar >/dev/null 2>&1; then bsdtar -xf "$archive" -C "$dest"
  else echo "No RAR extractor found (install unrar, unar, p7zip or libarchive)"; return 1
  fi
}

for d in vqa_bench instruct chatbot; do
  echo "extracting $d ..."
  extract "$RAW/$d/Img.rar" "$RAW/$d/images"
  rm -f "$RAW/$d/Img.rar"   # storage notice on the HPC: keep only the extracted images
done

echo "image counts:"
for d in vqa_bench instruct chatbot; do
  printf "  %-10s %s\n" "$d" "$(find "$RAW/$d/images" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l)"
done
du -sh "$RAW"
