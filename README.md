# Prompt Engineering & LoRA Fine-Tuning

Lab 4.1 — Modul 4 Pembelajaran Mesin

Fine-tuning LLM **Qwen2.5-1.5B-Instruct** menggunakan **LoRA (Low-Rank Adaptation)** dengan library [Unsloth](https://github.com/unslothai/unsloth) dan TRL `SFTTrainer`.

## Deskripsi

Notebook ini melakukan supervised fine-tuning (SFT) pada model pre-trained dengan adapter LoRA, sehingga training hemat memori dan bisa dijalankan di GPU gratis (Google Colab T4) berkat quantization 4-bit.

**Alur (IPO):**
- **Input:** model `unsloth/Qwen2.5-1.5B-Instruct` (4-bit) + dataset `teknium/OpenHermes-2.5` (100 sampel Q&A)
- **Proses:** format dataset ke template chat → pasang adapter LoRA (r=16, alpha=16) → training SFT 3 epoch
- **Output:** adapter LoRA tersimpan di `./lora_finetuned_model` + uji inference

## Konfigurasi

| Parameter | Nilai |
|---|---|
| Model | Qwen2.5-1.5B-Instruct (4-bit) |
| Max sequence length | 2048 |
| LoRA rank / alpha | 16 / 16 |
| Batch size × grad. accum. | 2 × 4 |
| Epoch | 3 |
| Learning rate | 2e-4 |
| Optimizer | AdamW 8-bit |

## Cara Menjalankan

1. Buka `Lab_4_1.ipynb` di Google Colab (runtime GPU T4).
2. Jalankan semua cell — dependensi (`unsloth`, `trl`, `datasets`) terinstal otomatis di cell pertama.
3. Setelah training selesai, adapter LoRA tersimpan dan cell terakhir menguji model dengan prompt contoh.

## Hasil

Model hasil fine-tuning mampu menjawab pertanyaan dengan format instruksi, contohnya prompt *"Why sky is blue?"* dijawab dengan penjelasan Rayleigh scattering.
