<div dir="rtl">

# کانسپت‌لب (ConceptLab v3.0) — میزکار پایتون‌محور سوپرلرنر هیبریدی و کشف چارچوب مفهومی

**کانسپت‌لب (ConceptLab v3.0)** یک میزکار محلی، امن و **پایتون‌محور (Python-First)** برای **اپیدمیولوژیست‌ها، آمارشناسان زیستی و پژوهشگران بالینی و علوم اجتماعی** است که تمام تحلیل‌های علمی و معتبر سوپرلرنر را **به‌صورت کامل در پایتون** اجرا می‌کند (روی ویندوز به‌صورت خودکار از **`scikit-learn` + `joblib`** استفاده می‌کند و در محیط‌های سبک‌تر روی موتور خالص NumPy/SciPy اجرا می‌شود)، و **پل R (R Bridge)** را صرفاً به‌صورت اختیاری برای پکیج‌های اختصاصی R (مثل `mgcv::gam`) نگه می‌دارد.

**امکانات کلیدی نسخه ۳.۰:**
- **بهینه‌ساز محدب گواهی‌شده (Analytic Gradient + KKT Gap ≤ 1e-6)** به‌همراه وزن‌های میانگین بیرونی (±SD)، وزن‌های نهایی **Full-Development Refit**، و مقایسه **Discrete SL** در برابر **Convex SL**.
- **طراحی‌های ضد نشت داده در تقسیم فولدها**: پشتیبانی از **Stratified/Random**، **Grouped K-Fold** (گروه‌بندی بر اساس فرد/کلینیک/خوشه در تمام لایه‌ها) و **Chronological Time Split** (تقسیم زمانی با Gap قابل تنظیم).
- **جایگذاری ایمن برای استقرار (`Median + __MISSING__ Category`)** در کنار Gower k-NN، MICE بدون پیامد و Random Forest.
- **بسته قفل‌شده مدل (Frozen Bundle) و امتیازدهی فایل CSV خارجی** (با مدیریت ایمن دسته‌های جدید و مقادیر گم‌شده)، **بوت‌استرپ زوجی ۵۰۰ تکراری (Paired Bootstrap 95% CI)**، و خروجی یک‌کلیکی `predictions.csv`، `weights_kkt.csv`، `repeats.csv` و **پاراگراف روش‌شناسی TRIPOD+AI**.

> نسخه انگلیسی این راهنما در فایل [README.md](./README.md) موجود است.

---

## ۱. دانلود از GitHub Releases، پیش‌نیازها و نصب روی ویندوز

- **دانلود آخرین نسخه آماده:** از بخش **[GitHub Releases](https://github.com/Hamid080/conceptlab/releases)** دریافت کنید.

### مرحله ۱: نصب زبان R (پیش‌نیاز یادگیرنده‌های R / پیشنهادی)
۸ یادگیرنده پایه به‌صورت داخلی بدون نصب هیچ پیش‌نیاز اضافی اجرا می‌شوند، اما برای استفاده از کنسول نصب پکیج R (`install.packages(...)`) و یادگیرنده‌های واقعی CRAN (`glmnet`، `ranger`، `xgboost`، `SuperLearner`، `mgcv`، `e1071` و غیره)، نصب **R** لازم است:
1. R را مستقیماً از CRAN دانلود و نصب کنید: `https://cran.r-project.org/` (ویندوز: `https://cran.r-project.org/bin/windows/base/` | مک: `https://cran.r-project.org/bin/macosx/`).
2. پس از نصب، کانسپت‌لب به‌طور خودکار مسیر `Rscript` را پیدا می‌کند (یا می‌توانید مسیر دلخواه خودتان را در بخش **`R Packages`** داخل برنامه وارد کنید).

### مرحله ۲: نصب پایتون (Python 3.10 یا بالاتر — در اجرای از سورس)
1. به سایت رسمی پایتون بروید و نسخه ویندوز را دانلود کنید:
</div>

`https://www.python.org/downloads/windows/`

<div dir="rtl">

2. در صفحه اول نصاب ویندوز، حتماً تیک گزینه **`Add Python to PATH`** (یا `Add python.exe to PATH`) را بزنید و روی **Install Now** کلیک کنید.

### مرحله ۳: اجرای یک‌کلیکی برنامه روی ویندوز
1. فایل زیپ دانلودشده از [GitHub Releases](https://github.com/Hamid080/conceptlab/releases) را از حالت فشرده خارج (Extract) کنید.
2. وارد پوشه `conceptual_framework_lab` شوید.
3. روی فایل زیر **دابل‌کلیک** کنید:
</div>

```text
start_windows.bat
```

<div dir="rtl">

**(روش جایگزین با PowerShell):**
</div>

```powershell
powershell -ExecutionPolicy Bypass -File setup_windows.ps1
.\start_windows.bat
```

<div dir="rtl">

**فایل `start_windows.bat` به‌صورت هوشمند و خودکار این کارها را انجام می‌دهد:**
- **مراحل انجام‌شده را رد (SKIP) می‌کند:** اگر محیط مجازی (`.venv`) از قبل ساخته شده باشد و فایل `requirements_windows.txt` تغییری نکرده باشد (بررسی با هش SHA-256)، دوباره نصب انجام نمی‌دهد و برنامه فوراً اجرا می‌شود. (در صورت نیاز به نصب مجدد از صفر، دستور `start_windows.bat --fresh` را اجرا کنید.)
- اگر نسخه جدید کتابخانه تازه‌ای اضافه کرده باشد، فقط همان موارد جدید را نصب می‌کند.
- فایل `Rscript.exe` را بررسی و پکیج‌های محلی `data\r_libs` را حفظ می‌کند.
- سرور محلی را روی پورت `8765` بالا می‌آورد و مرورگر شما را به‌طور خودکار در آدرس زیر باز می‌کند:
</div>

`http://127.0.0.1:8765`

<div dir="rtl">

### مرحله ۴: به‌روزرسانی هوشمند نسخه قبلی (Update) بدون از دست رفتن اطلاعات
هر زمان نسخه جدیدتری از فایل `ConceptLab_Windows_Ready.zip` را دریافت کردید:
- **روش اول (آپدیتر هوشمند `update_windows.bat`):** فایل زیپ جدید را در یک پوشه باز کنید، روی **`update_windows.bat`** دابل‌کلیک کنید و مسیر پوشه نصب قبلی خود را وارد کنید (یا در PowerShell دستور `setup_windows.ps1 -TargetDir "C:\path\to\old\conceptual_framework_lab"` را بزنید). این اسکریپت:
  - اگر پوشه از قبل وجود داشته باشد: فقط فایل‌های برنامه را **آپدیت** می‌کند و **`.venv`، پروژه‌ها/مدل‌های ذخیره‌شده (`data\projects`) و پکیج‌های R (`data\r_libs`) را کاملاً حفظ کرده** و مراحل تکراری را رد می‌کند.
  - اگر پوشه جدید باشد: نصب را از صفر در آن مسیر انجام می‌دهد.
- **روش دوم (اکسترکت مستقیم روی پوشه قبلی):** فایل زیپ جدید را مستقیم روی پوشه قبلی اکسترکت کنید (Replace) و `start_windows.bat` را بزنید؛ چون `.venv` و `data` در زیپ نیستند، همه داده‌ها و پکیج‌های قبلی شما حفظ می‌شوند.

---

## ۲. نصب روی لینوکس، مک و ترموکس (Termux)

### لینوکس / مک:
</div>

```bash
cd conceptual_framework_lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements_windows.txt
python3 run.py --open-browser
```

<div dir="rtl">

### ترموکس (اندروید — Python 3.14):
</div>

```bash
pkg install -y python-numpy python-pandas python-scipy tur-repo && pkg install -y r-base
pip install --only-binary=:all: starlette uvicorn python-multipart openpyxl networkx
cd /data/data/com.termux/files/home/conceptual_framework_lab
python3 run.py
```

<div dir="rtl">

---

## ۳. نصب پکیج‌های R با همان کد دقیق R (R Package Console)

در نوار بالای برنامه، روی دکمه **`R Packages`** کلیک کنید (چراغ سبز نشان‌دهنده آماده بودن R و چراغ خاکستری نشان‌دهنده عدم شناسایی R است).

در پنجره بازشده:
1. می‌توانید **مسیر دقیق `Rscript.exe`** و آینه CRAN را در صورت نیاز تنظیم و ذخیره کنید.
2. در کادر کد R، **دقیقاً همان دستوری که در محیط R می‌زنید** بنویسید و **`Run Exact R Code`** را بزنید:
</div>

```r
install.packages("glmnet")
install.packages(c("ranger", "xgboost", "SuperLearner", "e1071"))
```

<div dir="rtl">

- تمام پکیج‌های نصب‌شده داخل پوشه محلی پروژه (`data/r_libs`) ذخیره می‌شوند؛ بنابراین **نیازی به دسترسی Administrator در ویندوز ندارید**.
- روی ویندوز، CRAN نسخه‌های باینری از پیش کامپایل‌شده (`.zip`) را نصب می‌کند و پکیج‌ها خیلی سریع آماده می‌شوند.
- به محض نصب یک پکیج (مثلاً `mgcv` برای `mgcv::gam`، `glmnet`، `ranger`، `xgboost`، `e1071`، `SuperLearner`)، یادگیرنده مربوط به آن در **مرحله ۴** به‌طور خودکار فعال (Ready) می‌شود.
- **افزودن یادگیرنده سفارشی R (Custom R Learner):** در بخش کشویی پایین مودال `R Packages` می‌توانید هر پکیج جدید دیگری که نصب کرده‌اید (مثلاً `gbm`) را با چند خط کد R (`train_df`, `test_df`, `y_target`, `cls_names` و خروجی `pred_df`) به فهرست یادگیرنده‌های برنامه اضافه کنید.

---

## ۴. راهنمای کامل ۵ مرحله کار با برنامه

### مرحله ۱: ورود مجموعه‌داده‌ها و هم‌ترازی (Datasets & Alignment)
- فایل‌های `.csv`، `.tsv`، `.xlsx` یا `.json` خود را بکشید و رها کنید (پشتیبانی هم‌زمان از چند دیتاست مثلاً چند موج، چند مرکز بالینی، یا چند گروه).
- یا یکی از سناریوهای آماده را با یک کلیک بارگذاری کنید:
  - **`clinical_causal_sl`**: دو مرکز بالینی با متغیرهای کمی و کیفی، اثر درمانی غیرخطی، و حدود ۶٪ داده گم‌شده واقعی برای آزمایش کامل k-NN و سوپرلرنر علی.
  - **`workplace_wellbeing`**: سه گروه کاری با ۵ سازه پنهان، میانجی‌گری، تعدیل‌گری و گویه نویزی.
  - **`student_retention`**: دو پردیس دانشگاهی با متغیرهای ترکیبی عددی/کیفی و ستون‌های با هم‌پوشانی جزئی.
- هم‌پوشانی ستون‌ها و میزان انحراف توزیع بین دیتاست‌ها (`Drift / SMD / Kruskal p`) به‌صورت خودکار محاسبه می‌شود.

### مرحله ۲: کشف چارچوب اولیه با چند ماشین (Multi-Machine Discovery)
۶ ماشین تحلیلی به‌طور هم‌زمان داده‌ها را بررسی می‌کنند و چارچوب اولیه (`v1`) را می‌سازند:
1. **ماشین کشف عامل پنهان (EFA + Parallel Analysis + Promax)**
2. **ماشین گراف همبستگی جزئی (Precision Matrix / Partial-Corr)**
3. **ماشین گراف علی (PC Skeleton + V-Structures + Meek + Residual Asymmetry DAG)**
4. **ماشین روابط غیرخطی (Cross-Validated GBDT + Distance Correlation)**
5. **اسکنر میانجی‌گری و تعدیل‌گری (Mediation & Moderation Scanner)**
6. **سنتزکننده اجماع بین دیتاست‌ها (Cross-Dataset Consensus)**

### مرحله ۳: استودیو تعاملی چارچوب مفهومی (Framework Studio)
- در گراف SVG تعاملی، گره‌ها را جابه‌جا کنید، سازه جدید بسازید (`+ Construct`)، گویه‌ها را تغییر دهید، نوع و نقش سازه‌ها (`exogenous`, `mediator`, `moderator`, `outcome`, `control`) را ویرایش کنید، یا با حالت `Connect Edge` مسیرهای `direct`، `mediates`، `moderates` و `correlates` اضافه کنید.
- می‌توانید از دستیار هوشمند (**Co-Pilot** آفلاین یا متصل به OpenAI / Gemini / Ollama) هم نظر مشورتی بگیرید و نسخه‌های جدید (`v2`, `v3`, ...) ذخیره و مقایسه کنید.

### مرحله ۴: آزمایشگاه سوپرلرنر علی و مدل‌سازی (Causal Super Learner & Model Lab)

در این مرحله تمام امکانات مدل‌سازی پیشرفته و علی در اختیار شماست:

1. **تعریف متغیر پاسخ ($Y$) و پیش‌بین‌ها ($W$) به‌صورت کمی یا کیفی:**
   - نوع متغیر پاسخ ($Y$) را **`Quantitative`** (کمی / رگرسیون) یا **`Qualitative`** (کیفی / طبقه‌بندی دودویی یا چندکلاسه) انتخاب کنید.
   - برای هر یک از متغیرهای پیش‌بین (و متغیر مداخله/تیمار $A$) نیز نوع **`Quantitative`** یا **`Qualitative`** را مشخص کنید.
   - برای هر متغیر کیفی (چه پاسخ، چه تیمار، چه پیش‌بین‌ها)، منوی **`Reference Level`** باز می‌شود و می‌توانید **سطح مرجع (`relevel`) را هر زمان تغییر دهید**. ضرایب کنتراست مدل و برآوردهای علی دقیقاً نسبت به همان سطح مرجع محاسبه و نمایش داده می‌شوند.

2. **تفسیر علی روی چارچوب پیش‌بینی (Causal Super Learner):**
   - حالت **`Causal Super Learner`** را انتخاب کنید و متغیر **درمان / مواجهه ($A$)** را برگزینید.
   - با کلیک روی **`Auto-Select Backdoor Set from DAG`**، برنامه بر اساس گراف علی مرحله ۳، مجموعه‌ی مخدوش‌گرهای پیش‌تیماری مجاز (Backdoor Set) را به‌طور خودکار انتخاب می‌کند و **متغیرهای میانجی (Mediators)** و **تصادم‌گرها (Colliders)** را برای جلوگیری از سوگیری حذف و هشدار می‌دهد.
   - خروجی علی:
     - برای مواجهه **کیفی**: برآورد **G-Computation ATE** و **Doubly Robust TMLE ATE** با بازه اطمینان ۹۵٪، مقدار $p$، بررسی Positivity، و در صورت دودویی بودن پاسخ، **Risk Ratio (RR)** و **Odds Ratio (OR)** نسبت به سطح مرجع.
     - برای مواجهه **کمی**: شیب علی **Double/Debiased Machine Learning (DML)**، اثر تغییر **+1 SD**، و منحنی دوز-پاسخ ۵ چندکی (`10%, 25%, 50%, 75%, 90%`).

3. **ممیزی پیش از مدل‌سازی (Riley 2018 & Weberpals 2024) و تنظیم درصد تقسیم داده (Train / Test Split %):**
   - با دکمه **`Run Missingness & Sample-Size Audit`** می‌توانید درصد ردیف‌های کامل، تعداد پارامترهای مؤثر ($p_{\text{eff}}$)، دسته‌های کم‌تعداد ($<10$)، شیوع طبیعی پیامد (بدون استفاده خودکار از SMOTE/بالانس مصنوعی)، حداقل حجم نمونه **Riley (2018)**، و شاخص‌های تشخیصی داده‌های گم‌شده (**ASMD**، **Missingness AUC** و **$p$-value ارتباط با پیامد**) را بررسی کنید.
   - در بخش **Data Splitting** می‌توانید درصد تقسیم **آموزش (Train / Development)** و **آزمون دست‌نخورده (Untouched Holdout Test)** را به دلخواه تغییر دهید (`80/20`، `70/30`، هر مقدار دلخواه بین ۵۰ تا ۱۰۰٪، یا `100/0` برای Nested CV روی کل نمونه). مدل نهایی قفل‌شده یک‌بار روی مجموعه Test دست‌نخورده با **بازه اطمینان ۹۵٪ بوت‌استرپ** ارزیابی می‌شود.

4. **مدیریت داده‌های گم‌شده بدون نشت داده و بدون استفاده از پیامد (Outcome-Free & Fold-Isolated):**
   - امکان انتخاب از بین ۵ روش کاملاً ایزوله درون هر فولد: **`Gower k-NN`** (پیش‌فرض پیشنهادی برای داده‌های ترکیبی کیفی و کمی)، **`MICE Chained Equations`** (بدون استفاده از متغیر پیامد)، **`Random Forest (missForestPredict-style)`**، **`Median / Mode`** (خط پایه)، و **`Euclidean k-NN`**، به‌همراه گزینه اختیاری افزودن نشانگرهای دودویی داده‌های گم‌شده (`is_missing_*`).

5. **ساختار اعتبارسنجی متقابل تودرتوی تکراری (Repeated Nested CV)، کالیبراسیون و منحنی تصمیم‌گیری (DCA):**
   - تعیین دقیق ۳ عدد دلخواه: **تکرارها (`Repeats` = $R$)**، **فولدهای بیرونی (`Outer Folds` = $K_{\text{out}}$)** و **فولدهای درونی (`Inner Folds` = $K_{\text{in}}$)** (**Outer CV = $R \times K_{\text{out}}$** و **Inner CV = $K_{\text{in}}$**).
   - انتخاب تابع زیان متالرونر (**`Log-Loss`** یا **`Brier`**)، گزینه کالیبراسیون مجدد **Platt** درون فولد، و آستانه تصمیم دلخواه ($p_t$).
   - گزارش جامع طبق استانداردهای **Van Calster (2025)** و **TRIPOD+AI**: شامل **AUROC**، **AUPRC**، **Brier** و **Scaled Brier (IPA)**، **عرض از مبدأ و شیب کالیبراسیون + نمودار Calibration Curve**، **منحنی تحلیل تصمیم‌گیری (DCA Net Benefit)**، **جدول آستانه‌های عملیاتی** (حساسیت، ویژگی، PPV، NPV، نرخ هشدار)، **تغییرپذیری در سطح تکرارها (Repeat-Level Variability)**، و **اهمیت گروهی متغیرها (Grouped Permutation Importance)**.

5. **کتابخانه یادگیرنده‌ها (۸ مدل آماده پیش‌فرض بدون نیاز به نصب!) + ذخیره، مقایسه و ترکیب مدل‌ها:**
   - هر ۸ یادگیرنده اصلی به‌صورت **پیش‌فرض و داخلی (بدون نیاز به نصب پکیج جداگانه)** آماده اجرا هستند: **Prevalence / Mean Baseline**، **Logistic / Linear Regression (GLM)**، **Ridge Regression**، **Lasso Regression**، **Elastic Net**، **Generalized Additive Model (GAM)**، **Random Forest** و **XGBoost (Regularized GBDT)** (در کنار یادگیرنده‌های اختیاری R).
   - هر اجرا در **ثبت مدل‌های ذخیره‌شده (Saved Models Registry)** ذخیره می‌شود.
   - می‌توانید چند مدل ذخیره‌شده را تیک بزنید و:
     - **`Compare Selected Models`**: مقایسه رتبه‌بندی RMSE / Log-Loss / AUC، انحراف معیار بین فولدها، برآوردهای علی، و آزمون $t$ زوجی بین فولدهای بیرونی.
     - **`Combine Selected Models & Save`**: ترکیب مدل‌های ذخیره‌شده با وزن‌های بهینه **Super Learner**، میانگین ساده (`Equal Averaging`) یا وزن‌دهی معکوس خطا (`Inverse-Loss`) و ذخیره مدل ترکیبی جدید.

### مرحله ۵: ارزیابی جامع چارچوب و اصلاح نقاط ضعف (Diagnostics & Fix Studio)
- امتیاز **Usefulness Score (0 تا 100)**، فهرست **نقاط قوت** و **نقاط ضعف** (شاخص‌های ضعیف، مسیرهای بی‌معنی، روابط جاافتاده در آزمون d-Separation، شکاف پیش‌بینی غیرخطی، و ناپایداری بین دیتاست‌ها) را ببینید.
- اصلاحات پیشنهادی را انتخاب کنید و با یک کلیک نسخه جدید (`v2`، `v3`...) بسازید و خروجی گزارش Markdown یا JSON بگیرید.

---

## ۵. اجرای تست‌های خودکار و عیب‌یابی

### اجرای تست‌های برنامه:
```bash
cd conceptual_framework_lab
python3 -m unittest discover -s tests -v
```

### عیب‌یابی سریع (ویندوز و مک):
- **پیغام `Python was not found`**: هنگام نصب پایتون تیک `Add Python to PATH` را بزنید و یک‌بار پنجره Command Prompt را ببندید و دوباره باز کنید.
- **هشدار Windows SmartScreen هنگام اجرای `start_windows.bat` یا فایل نصبی**: روی **More info** و سپس **Run anyway** کلیک کنید.
- **هشدار Gatekeeper در macOS**: روی برنامه راست‌کلیک کرده و **Open** را بزنید، یا در *System Settings → Privacy & Security → Open Anyway* اجازه اجرا بدهید (یا در ترمینال دستور `xattr -cr <app-folder>` را اجرا کنید).
- **نیافتن R در ویندوز**: از نصب R مطمئن شوید؛ سپس در برنامه دکمه **`R Packages`** را بزنید و مسیر دقیق فایل `Rscript.exe` (مثلاً `C:\Program Files\R\R-4.4.1\bin\x64\Rscript.exe`) را ذخیره کنید.
- **تغییر پورت برنامه (مثلاً پورت 9000)**:
```cmd
.venv\Scripts\python.exe run.py --port 9000 --open-browser
```

---

## ۶. مجوز استفاده و استناد علمی
- **مجوز (License):** این پروژه تحت مجوز **[PolyForm Noncommercial License 1.0.0](./LICENSE)** منتشر شده است (رایگان برای استفاده شخصی، آموزشی و پژوهش‌های غیرتجاری؛ برای مجوز تجاری با `dsuportr@gmail.com` تماس بگیرید).
- **استناد (Citation):** برای استناد علمی از شناسه DOI **[10.5281/zenodo.24830217](https://doi.org/10.5281/zenodo.24830217)** یا دکمه **Cite this repository** در گیت‌هاب (مبتنی بر فایل [CITATION.cff](./CITATION.cff)) استفاده کنید.

</div>
