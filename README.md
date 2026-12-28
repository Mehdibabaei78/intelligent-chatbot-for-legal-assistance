# چت‌بات حقوقی / Legal Assistance Chatbot

چت‌بات وب انگلیسی‌زبان برای پاسخ به پرسش‌های حقوقی پایه با استفاده از مجموعه داده LegalQAEval.
هر پرسش را دسته‌بندی می‌کند، در صورت ابهام شفاف‌سازی می‌خواهد، شواهد را با جستجوی ترکیبی بازیابی می‌کند و پاسخی با ارجاع (citation) برمی‌گرداند.
این سامانه **اطلاعات حقوقی عمومی می‌دهد، نه مشاوره حقوقی**.

> **هشدار / Disclaimer:** پاسخ‌ها اطلاعات حقوقی عمومی هستند و جایگزین مشاوره یک وکیل دارای پروانه نیستند.

- پشته فناوری: Python 3.11+ (تست‌شده روی 3.12)، FastAPI، Streamlit، `sentence-transformers` (`BAAI/bge-small-en-v1.5`)، FAISS، `rank-bm25`، scikit-learn، `evaluate`/`sacrebleu`، pytest.
- مشخصات: `Spec.md`. بررسی مجموعه داده: `docs/DATASET_REVIEW.md`. تصمیم‌ها و انحراف‌ها: `docs/DECISIONS.md`.
- گزارش ارزیابی: `eval/report.md` (و `eval/report.json`).

## معرفی / Introduction

این پروژه یک چت‌بات حقوقی با معماری بازیابی‌محور (RAG) است که پرسش‌های انگلیسی را پردازش می‌کند، دسته حقوقی را تشخیص می‌دهد، در صورت نیاز شفاف‌سازی می‌خواهد و پاسخ را فقط بر پایه شواهد بازیابی‌شده و با ارجاع تولید می‌کند.

## قابلیت‌ها / Features

- دسته‌بندی پرسش به یکی از دسته‌های: contract, criminal, intellectual_property, family, employment, property, other.
- تشخیص ابهام: حوزه قضایی، نوع قرارداد، یا انتخاب دسته نزدیک.
- بازیابی ترکیبی (FAISS + BM25 با RRF) و آستانه اطمینان برای رد پرسش‌های خارج از شواهد.
- پاسخ با ارجاع `[S1]` و بازگرداندن فقط منابع استنادشده.
- رد پرسش‌های غیرحقوقی و پیام‌های اضطراری (ارجاع به خدمات اضطراری/وکیل).
- ثبت بازخورد ۱–۵ بدون ذخیره متن پیام.
- حالت آفلاین با LLM Mock برای تست و توسعه.

## معماری / Architecture

```
User -> Streamlit UI -> FastAPI (/chat)
        -> Safety (urgency, scope)
        -> Classifier (LogReg on embeddings) + ambiguity rules
        -> Hybrid retriever (FAISS + BM25, RRF, threshold)
        -> LLM (mock or OpenAI-compatible) with strict JSON schema
        -> Citation check -> answer / clarify / refuse / error
```

- داده تست هرگز ایندکس، آموزش، few-shot یا تنظیم آستانه نمی‌شود.
- متن مجموعه داده و ورودی کاربر همواره داده است، نه دستور.

## ساختار پوشه‌ها / Project layout

```text
config.yaml                 همه آستانه‌ها، مسیرها، اهداف
.env.example                متغیرهای محیطی (کپی به .env؛ هرگز .env را commit نکنید)
requirements.txt            وابستگی‌های نسخه‌دار
prompts/                    فایل‌های prompt نسخه‌دار (classify, answer, zero/few/structured few-shot)
src/config.py               بارگذاری config و env
src/data/                   adapter، cleaning، labeling، split، chunking، rebuild یک‌دستوری
src/retrieval/              embedding، ایندکس FAISS+BM25، جستجوی ترکیبی (RRF)
src/nlp/                    classifier (LogReg روی embedding)، قواعد ambiguity/safety، schema JSON، آموزش
src/llm/                    رابط client، Mock LLM، provider سازگار با OpenAI، بارگذاری prompt
src/chat/                   pipeline، session store، feedback log، پیام‌های safety، factory
src/api/                    اپ FastAPI (POST /chat، POST /feedback، GET /categories)
src/ui/                     اپ Streamlit
eval/                       run.py، metrics.py، موارد ابهام، CSVهای human review، اسکریپت‌های survey، گزارش
tests/                      تست‌های واحد و end-to-end آفلاین (pytest، Mock LLM)
docs/                       DECISIONS.md، DATASET_REVIEW.md
data/                       داده خام و پردازش‌شده، splitها، feedback (به جز قانون‌های raw cache، git-ignored)
artifacts/                  classifier آموزش‌دیده + ایندکس بازیابی (git-ignored، با دستورها rebuild می‌شود)
models/                     کپی اختیاری مدل embedding (git-ignored)
```

## پیش‌نیازها و نصب / Setup

```bash
# 1) محیط مجازی (Python 3.11 یا 3.12)
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt     # Windows (Git Bash)
# source .venv/bin/activate && pip install -r requirements.txt  # Linux/macOS

# 2) فایل محیطی (پیش‌فرض از Mock LLM آفلاین استفاده می‌کند)
cp .env.example .env

# 3) مدل embedding (BAAI/bge-small-en-v1.5، حدود 130MB) - در اولین استفاده دانلود می‌شود.
#    اگر دانلود Hugging Face ناپایدار بود، کپی محلی را در models/bge-small-en-v1.5/ قرار دهید
#    (config.json، فایل‌های tokenizer، model.safetensors)؛ به‌طور خودکار شناسایی می‌شود.
```

در اولین استفاده، `sentence-transformers` مدل `BAAI/bge-small-en-v1.5` را از Hugging Face دانلود می‌کند.
classifier و index نام مدل `BAAI/bge-small-en-v1.5` را به عنوان هویت artifact ذخیره می‌کنند.

## بازسازی کامل / Rebuild everything

```bash
python -m src.data.build_dataset      # دانلود raw (در صورت نیاز)، clean، label، merge، split، chunk، export CSV برچسب تست
python -m src.nlp.train               # آموزش Logistic Regression، نوشتن artifacts/classifier.joblib + metrics
python -m src.retrieval.build_index   # ساخت ایندکس FAISS + BM25 از chunkهای train+val (test هرگز ایندکس نمی‌شود)
```

`build_dataset` می‌نویسد:
- `data/processed/records.jsonl`، `data/processed/chunks.jsonl`، `data/processed/splits/{train,val,test}.jsonl`
- `data/processed/data_report.json` (شمارش‌ها، دسته‌های ادغام‌شده، خلاصه split)
- `eval/human_review/test_labels.csv` و `eval/human_review/test_labels_reviewed.csv` (241 ردیف برای human review)

## اجرای اپ / Run the app

```bash
# API (ترمینال 1)
uvicorn src.api.main:app --host 127.0.0.1 --port 8000

# UI (ترمینال 2)
streamlit run src/ui/app.py
# UI مقدار LEGAL_API_URL را می‌خواند (پیش‌فرض http://127.0.0.1:8000)
```

نمونه درخواست‌ها:

```bash
curl -s http://127.0.0.1:8000/categories

curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo-1","message":"Can my employer fire me without notice?","category":null}'
# -> {"type":"clarify","text":"Which country or state does this apply to?", ...}

curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo-1","message":"California","category":null}'
# -> {"type":"answer", "text":"... [S1] ...", "sources":[...], "message_id":"..."}

curl -s -X POST http://127.0.0.1:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo-1","message_id":"<message_id>","rating":5}'
```

### قرارداد API / API contract

| Endpoint | Request | Response |
| --- | --- | --- |
| `POST /chat` | `{session_id, message, category \| null}` | `{type, text, category, confidence, options[], sources[], message_id}` |
| `POST /feedback` | `{session_id, message_id, rating: 1-5}` | `{ok, message_id, rating}` (404 برای message/session ناشناخته، 422 برای rating نامعتبر) |
| `GET /categories` | - | `{categories: [...]}` |

- `type` یکی از `answer`، `clarify`، `refuse`، `error` است.
- آیتم‌های `sources[]`: `{id: "S1", chunk_id, record_id, source, category, score}`؛ فقط منابع استنادشده برگردانده می‌شوند.
- `options[]` شامل انتخاب دسته (ابهام دسته، ناسازگاری دسته انتخابی با classifier، یا پیشنهاد دسته در refusal) است.
- مقدار `category` ناشناخته HTTP 422 برمی‌گرداند. `category` می‌تواند `null`، `"auto"` یا نام دسته باشد.

### قابلیت‌های UI / UI features

انتخاب دسته با گزینه Auto، تاریخچه چت، دسته تشخیص‌داده‌شده + confidence، منابع (قابل بازشدن، با chunk id و score)، امتیاز ۱–۵ با دکمه ارسال، دکمه پاک کردن مکالمه، دکمه‌های گزینه برای شفاف‌سازی، و یادآوری دائمی "not legal advice".
State مکالمه فقط در session state مرورگر است؛ feedback به صورت anonymous و بدون متن پیام ذخیره می‌شود.

## تغییر به LLM واقعی / Switch to a real LLM

Provider پیش‌فرض Mock LLM آفلاین است. برای استفاده از OpenAI، Groq، Together، Ollama یا هر endpoint سازگار با OpenAI:

```dotenv
# .env
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://api.openai.com/v1      # یا https://api.groq.com/openai/v1، http://localhost:11434/v1، ...
LLM_MODEL=gpt-4o-mini
LLM_API_KEY=sk-...                           # این متغیر env را می‌خواند (llm.api_key_env) - هرگز commit نکنید
```

سپس API را restart کنید و `python eval/run.py` را دوباره اجرا کنید تا گزارش با اعداد واقعی بازسازی شود.
ارزیابی فعلی پروژه با مدل `gpt-4o-mini` از طریق AvalAI (`LLM_BASE_URL=https://api.avalai.ir/v1`) انجام شده است؛ کلید فقط در `.env` محلی قرار می‌گیرد و commit نمی‌شود.
با کلید واقعی، `python -m src.data.build_dataset` هم برچسب‌گذاری دسته را به LLM تغییر می‌دهد (`label_source: llm:<model>`)؛ برای حفظ برچسب‌های weak deterministic، `data.labeling.method: weak_keyword` را در `config.yaml` تنظیم کنید.

## تست‌ها / Tests

```bash
python -m pytest -q
```

همه تست‌ها آفلاین اجرا می‌شوند با fixtureهای کوچک، hashing embedder، classifier/retriever stub و LLM mock/scripted.
پوشش شامل: config، cleaning، adapter، chunking، labeling، split near-duplicate، رندر prompt، schema JSON classifier، Mock LLM، save-load classifier/retriever، همه موارد ambiguity/error در pipeline، اعتبارسنجی API، و یک flow end-to-end mock برای chat + feedback.

## ارزیابی / Evaluation

```bash
python eval/run.py                       # ارزیابی کامل -> eval/report.md + eval/report.json
python eval/run.py --skip-e2e            # فقط category + retrieval + relevance
python eval/survey/make_survey.py        # ساخت survey pack از eval/outputs/test_outputs.jsonl
python eval/survey_analysis.py           # تحلیل eval/survey/responses.csv -> eval/survey/results.json
```

`eval/run.py` اندازه می‌گیرد:
- دقت دسته + macro-F1 روی برچسب‌های تست human-reviewed (pending تا review شود) و agreement با auto labels به صورت جدا (NOT ground truth).
- صحت پاسخ روی 100 مورد تست (human judgment pending؛ CSV در `eval/human_review/answer_review.csv`).
- مدیریت ابهام روی 30 مورد ambiguous + 30 مورد clear (`eval/ambiguity_cases.jsonl`؛ auto check الان، human review pending در `eval/human_review/ambiguity_review.csv`).
- BLEU (corpus، 0-100) و ROUGE-L F1 در برابر gold answers؛ refusalها امتیازدهی می‌شوند، نه حذف.
- Recall@5 روی validation (test هرگز ایندکس نمی‌شود)، refusal rate، latency p95.
- مقایسه prompt: zero-shot vs few-shot vs structured few-shot روی validation.
- Relevance کاربر: سهم ratingهای 4-5 از `data/feedback.jsonl` و survey (pending).

گزارش نتایج human pending را "pending" و اهداف نرسیده را "missed" گزارش می‌کند.

### نتایج واقعی ارزیابی / Actual evaluation results (real LLM: gpt-4o-mini via AvalAI, 2026-12-29)

| Metric | Measured | Target | Status |
| --- | --- | --- | --- |
| Category accuracy (human-reviewed test labels) | pending (auto-label agreement: 85.9%, n=241; NOT ground truth) | ≥ 80% | pending |
| Answer correctness (human, 100 test cases) | pending | ≥ 80% | pending |
| Ambiguity handling (human, 30+30 cases) | pending (auto expected-behavior pass: 85.0%, n=60) | ≥ 80% | pending |
| BLEU (corpus, 0-100, refusals scored) | 0.60 | > 30 | missed |
| ROUGE-L (F1) | 0.0361 | report | reported |
| User relevance (share of ratings 4-5) | pending | > 70% | pending |
| Latency p95 | 5.85 s (gpt-4o-mini, n=241) | < 10 s | met |

Additional metrics:
- Recall@5 (validation، 241 query): **0.680**
- سهم queryهای validation بالاتر از آستانه بازیابی: **92.1%**
- Refusal rate روی آیتم‌های answerable تست: **82.0%** (نقطه ضعف اصلی؛ مدل واقعی سخت‌گیرتر از mock عمل کرد)
- شمارش نوع پاسخ (test): {"refuse": 206, "answer": 23, "clarify": 8, "error": 4}
- Latency: p50 0.000 s، p95 5.853 s، mean 1.996 s

مقایسه prompt روی validation (LLM واقعی gpt-4o-mini، 100 پرسش answerable):

| Variant | File | BLEU | ROUGE-L F1 | Refusal rate (answerable) | Latency p95 (s) |
| --- | --- | --- | --- | --- | --- |
| zero_shot | `prompts/answer_zero_shot_v1.txt` | 2.06 | 0.0519 | 70.0% | 6.634 |
| few_shot | `prompts/answer_few_shot_v1.txt` | 3.01 | 0.0652 | 62.0% | 6.624 |
| structured_few_shot | `prompts/answer_structured_few_shot_v1.txt` | 2.50 | 0.0595 | 61.0% | 6.730 |

- Few-shot exampleها فقط از train split می‌آیند. داده تست هرگز برای example، indexing یا tuning آستانه استفاده نمی‌شود.

### جریان human review / Human review workflow

1. `eval/human_review/test_labels_reviewed.csv`: پر کردن `human_category` (یکی از دسته‌های `config.yaml`) و `reviewer`. فقط ردیف‌های پر شده شمرده می‌شوند.
2. `eval/human_review/answer_review.csv`: علامت `human_correct` (yes/no) روی 100 مورد تست.
3. `eval/human_review/ambiguity_review.csv`: علامت `human_handled` (yes/no) روی 60 مورد.
4. Survey: کپی `eval/survey/responses_template.csv` به `eval/survey/responses.csv`، جمع‌آوری 10 rater × 15 پاسخ (balanced across categories)، سپس `python eval/survey_analysis.py`.
5. دوباره `python eval/run.py`.

## قوانین کاری رعایت‌شده / Working rules followed

- داده تست هرگز برای indexing، training، few-shot examples یا threshold tuning استفاده نمی‌شود (index splits = train + val؛ few-shot exampleها از train؛ آستانه‌ها روی validation تنظیم شده‌اند).
- متن مجموعه داده و ورودی کاربر داده تلقی می‌شوند، نه دستور (wording prompt، فیلد جداگانه question، بدون tool execution، citation check).
- هیچ secret در repo نیست؛ کلیدها از `.env` می‌آیند (نگاه کنید به `.env.example`).
- فرضیات و انحراف‌ها در `docs/DECISIONS.md` ثبت شده‌اند.
- هیچ داده شخصی ذخیره نمی‌شود: history در حافظه per session؛ feedback بدون متن پیام.

## تصاویر و اسکرین‌شات‌ها / Images and screenshots

در حال حاضر هیچ تصویر یا اسکرین‌شاتی در مخزن وجود ندارد. در صورت افزودن اسکرین‌شات از UI، آن‌ها را در مسیر `docs/images/` قرار دهید و مسیرها را در این بخش به‌روزرسانی کنید.

## سازنده / Author

- نام: مهدی بابایی (Mehdi Babaei)
- ایمیل: mehdibabaei1378@gmail.com
- LinkedIn: https://www.linkedin.com/in/mahdi-babaei-b80295456/
- GitHub: https://github.com/Mehdibabaei78
- GitLab: https://gitlab.com/mehdibabaei1378

## مجوز / License

این پروژه تحت مجوز MIT منتشر شده است (فایل `LICENSE`).