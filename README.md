# ConceptLab — Conceptual Framework & R-Powered Causal Super Learner Workbench

**Languages:** [English Guide](#english-guide) | [راهنمای فارسی (Persian Guide)](#persian-guide) | [Standalone RTL Persian README](./README_FA.md)

---

<a name="english-guide"></a>
## English Guide

**ConceptLab** is a cross-platform (Windows, Linux, macOS, Termux) local web application that turns a series of tabular datasets into an empirically tested conceptual framework and causal prediction pipeline. It combines multi-machine framework discovery, interactive causal DAG editing, an R-integrated **Causal Super Learner** with **Repeated Nested Cross-Validation**, fold-isolated **k-NN missing data imputation**, exact-R `install.packages(...)` support, saved model comparison & combination, and automated weakness diagnostics.

---

### 1. Windows Setup & One-Click Launch

#### Step 1: Install Python (3.10+)
1. Download Python for Windows from <https://www.python.org/downloads/windows/>.
2. On the first installer screen, check **`Add Python to PATH`** (or `Add python.exe to PATH`), then click **Install Now**.

#### Step 2 (Optional, Recommended): Install R for Windows
To use the built-in **R Package Console** (`install.packages(...)`) and real CRAN R learners (`glmnet`, `ranger`, `xgboost`, `SuperLearner`, `e1071`, etc.):
1. Download and install R for Windows from <https://cran.r-project.org/bin/windows/base/>.
2. ConceptLab automatically scans `PATH`, `R_HOME`, and `C:\Program Files\R\R-*\bin\x64\Rscript.exe`. You can also set a custom path anytime inside the app's **`R Packages`** modal.

#### Step 3: Unzip & Double-Click Start
1. Extract `ConceptLab_Windows_Ready.zip` into any folder on your PC.
2. Open the extracted `conceptual_framework_lab` folder.
3. Double-click **`start_windows.bat`** (or run `setup_windows.ps1` in PowerShell first).

`start_windows.bat` automatically:
- **Skips already-done tasks:** if `.venv` already exists and `requirements_windows.txt` is unchanged (tracked via `.venv\.requirements.sha256`), it skips recreating `.venv` and skips `pip install` so startup is instant.
- Installs only newly added or missing Python dependencies from `requirements_windows.txt` (pass `start_windows.bat --fresh` if you ever want to rebuild `.venv` from scratch).
- Detects `Rscript.exe` if installed and preserves all local R packages in `data\r_libs`.
- Launches the server and opens your default browser at **http://127.0.0.1:8765**.

#### Updating an Existing Windows Installation (Preserves Data, `.venv` & R Packages)
When you download a newer `ConceptLab_Windows_Ready.zip`:
- **Option A (Smart Updater):** Extract the new ZIP anywhere, double-click **`update_windows.bat`**, and paste the path of your existing `conceptual_framework_lab` folder (or run `setup_windows.ps1 -TargetDir "C:\path\to\conceptual_framework_lab"`). It updates only the app code (`backend/`, `frontend/`, scripts), **keeps your `.venv`, `data/projects/`, and `data/r_libs/` untouched**, and skips all already-installed steps! If you enter a brand-new folder path, it installs cleanly from scratch.
- **Option B (Direct Extract):** Extract the new ZIP directly over your existing `conceptual_framework_lab` folder (replace files when asked) and run `start_windows.bat` — `.venv/` and `data/` are preserved automatically.

---

### 2. Linux, macOS & Termux Setup

#### Linux / macOS:
```bash
cd conceptual_framework_lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements_windows.txt
python3 run.py --open-browser
```

#### Termux (Android aarch64, Python 3.14):
```bash
pkg install -y python-numpy python-pandas python-scipy tur-repo && pkg install -y r-base
pip install --only-binary=:all: starlette uvicorn python-multipart openpyxl networkx
cd /data/data/com.termux/files/home/conceptual_framework_lab
python3 run.py
```

---

### 3. Exact-R Package Installation & Custom R Learners

Click **`R Packages`** in the top bar (green indicator = R ready; gray = not detected).
1. Optionally override `Rscript.exe` path and CRAN mirror.
2. Enter **exact R code** identically to the R console and click **`Run Exact R Code`**:
```r
install.packages("glmnet")
install.packages(c("ranger", "xgboost", "SuperLearner", "e1071"))
```
- Packages install into a local writable library (`data/r_libs`) inside the project folder — **no Windows Administrator privileges required**.
- On Windows, CRAN prebuilt binary `.zip` packages install rapidly without needing C++/Fortran compilation.
- Installed packages automatically unlock the corresponding R learners in Stage 4 (`r_glm`, `r_rpart`, `r_nnet`, `r_mgcv_gam`, `r_glmnet_lasso`, `r_glmnet_enet`, `r_ranger_rf`, `r_xgboost`, `r_e1071_svm`, `r_superlearner`).
- You can also register **Custom R Learners** in the modal by providing an ID, required package, and R snippet mapping `train_df`/`test_df` to `pred_df`.

---

### 4. Complete 5-Stage Workflow

1. **Stage 1 — Datasets & Alignment**:
   - Upload multiple `.csv`, `.tsv`, `.xlsx`, or `.json` files, or load a built-in multi-dataset demo scenario (`clinical_causal_sl`, `workplace_wellbeing`, `student_retention`).
   - Inspect shared/partial/unique columns and cross-dataset drift (SMD + Kruskal-Wallis).
2. **Stage 2 — Multi-Machine Discovery**:
   - Runs 6 discovery engines: EFA (SMC + Parallel Analysis + Varimax + Promax), Graphical Partial Correlation, Causal DAG (PC skeleton + v-structures + Meek + residual asymmetry), GBDT Nonlinearity, Mediation & Moderation Scanner, and Cross-Dataset Consensus to generate framework `v1`.
3. **Stage 3 — Framework Studio (Interactive Causal DAG)**:
   - Drag constructs, add/remove nodes, map indicator columns, edit roles (`exogenous`, `mediator`, `moderator`, `outcome`, `control`), connect `direct` / `mediates` / `moderates` / `correlates` edges, save version snapshots, compare versions, and consult the built-in Co-Pilot (offline deterministic or optional OpenAI / Gemini / Ollama).
4. **Stage 4 — Causal Super Learner & Model Lab**:
   - **Quantitative & Qualitative Variables + Changeable Reference Levels**: Set the **Response ($Y$)**, **Exposure ($A$)**, and every **Predictor ($W$)** to `quantitative` or `qualitative`, and change the **Reference Level** (`relevel`) for any qualitative variable.
   - **Causal Interpretation on the Prediction Framework (Super Learner)**: Select an exposure $A$ and click **`Auto-Select Backdoor Set from DAG`** to choose valid pre-treatment confounders while automatically excluding mediators and colliders.
     - *Qualitative Exposure:* Cross-fitted **G-Computation ATE**, **Doubly Robust TMLE ATE** (95% CI, $p$-value, positivity clipping %, plus Risk Ratio & Odds Ratio for binary $Y$).
     - *Quantitative Exposure:* **Double/Debiased Machine Learning (DML)** slope, **+1 SD Shift ATE**, and 5-quantile **Dose-Response Curve**.
   - **Pre-Modeling Missingness & Sample-Size Audit (Riley 2018 / Weberpals 2024 / TRIPOD+AI)**: Click **`Run Missingness & Sample-Size Audit`** to check complete-case %, duplicate rows, effective parameters ($p_{\text{eff}}$), sparse categories ($<10$), natural outcome prevalence (no automatic SMOTE/undersampling), Riley minimum sample size, and per-variable missingness diagnostics (ASMD, Missingness-Model AUC, Outcome $p$-value).
   - **Configurable Train / Test Split (%)**: Adjust the **Train (Development) / Untouched Holdout Test** split slider/input (`80/20`, `70/30`, any custom `50–100%`, or `100/0` for full-sample Repeated Nested CV). Stratified splitting preserves natural outcome prevalence; the locked Super Learner is evaluated once on the untouched holdout test set with **200-draw bootstrap 95% CIs**.
   - **Missing Data (Outcome-Free & Fold-Isolated Imputation)**: Choose between **Gower Mixed-Type k-NN** (recommended default for categorical + continuous predictors), **Outcome-Free MICE Chained Equations**, **Random Forest (`missForestPredict`-style)**, **Median/Mode benchmark**, or **Euclidean k-NN**, plus optional binary missingness indicators (`is_missing_*`, off by default). Every imputer is fitted strictly inside each training fold with zero outcome leakage.
   - **Repeated Nested Cross-Validation & Proper Scoring**: Set **Repeats ($R$)**, **Outer Folds ($K_{\text{out}}$)**, and **Inner Folds ($K_{\text{in}}$)** (`Outer CV = R × K_out`, `Inner CV = K_in`), choose **Log-Loss** or **Brier** meta-learner loss, optional **inner-fold Platt logistic recalibration**, and a custom **Decision Threshold ($p_t$)**.
   - **Comprehensive Evaluation (Van Calster 2025 / Bates 2021)**: Reports **AUROC**, **AUPRC**, **Log-Loss**, **Brier Score**, **Scaled Brier (IPA)**, **Calibration Intercept & Slope + Calibration Curve (SVG)**, **Decision Curve Analysis (DCA) Net Benefit (SVG)** vs. Treat-All/Treat-None, an **Operational Threshold Table** (Sensitivity, Specificity, PPV, NPV, Alert Rate), **Repeat-Level Variability** (mean ± SD across repeats), and **Grouped Variable Permutation Importance** (permuting all dummy columns of each categorical predictor together).
   - **Learners, Registry, Compare & Combine**: All 8 core learners are **built-in by default with zero package installation required**: **Prevalence / Mean Baseline**, **Logistic / Linear Regression (GLM)**, **Ridge Regression**, **Lasso Regression**, **Elastic Net**, **Generalized Additive Model (GAM — penalized splines with binomial logit / gaussian)**, **Random Forest**, and **XGBoost (Regularized GBDT)** (plus optional external R learners). Save runs, **Compare** saved models with paired outer-fold tests, and **Combine** saved models via Optimal Super Learner convex weights, Equal Averaging, or Inverse-Loss weighting.
5. **Stage 5 — Diagnostics & Fix Studio**:
   - Computes the **0–100 Usefulness Score** across 6 subscores, highlights **Strengths** & **Weaknesses** (SEM fit, measurement reliability/HTMT, Shipley d-separation, GBDT predictive oracle gaps, mediation/moderation, cross-dataset robustness), applies 1-click fixes to generate `vN+1`, and exports Markdown/JSON reports.

---

### 5. Automated Tests & Troubleshooting

```bash
cd conceptual_framework_lab
python3 -m unittest discover -s tests -v
```

- **Windows SmartScreen warning on `start_windows.bat`**: Click *More info* → *Run anyway*.
- **`Python was not found`**: Re-run Python installer with *Add Python to PATH* checked, then reopen terminal.
- **Custom port**: `.venv\Scripts\python.exe run.py --port 9000 --open-browser`
- **Offline mode**: All statistical/ML engines and the Co-Pilot work 100% locally offline without any API keys.

---

<a name="persian-guide"></a>
<div dir="rtl">

## راهنمای فارسی (Persian Guide)

**(برای مطالعه نسخه مجزای راست‌به‌چپ فارسی، فایل [README_FA.md](./README_FA.md) را باز کنید.)**

**کانسپت‌لب (ConceptLab)** یک نرم‌افزار وب محلی (قابل اجرا روی ویندوز، لینوکس، مک و ترموکس) برای کشف چارچوب مفهومی از روی چند مجموعه‌داده، طراحی گراف علی (DAG)، اجرای **سوپرلرنر علی (Causal Super Learner)** با **اعتبارسنجی متقابل تودرتوی تکراری (Repeated Nested CV)**، نصب مستقیم پکیج‌های **R** با کد دقیق R، جایگذاری داده‌های گم‌شده با روش **k-NN**، ذخیره/مقایسه/ترکیب مدل‌ها، و عیب‌یابی و اصلاح نقاط ضعف چارچوب است.

### ۱. نصب و راه‌اندازی سریع روی ویندوز
1. **نصب پایتون (`3.10+`)**: از لینک `https://www.python.org/downloads/windows/` دانلود و نصب کنید و حتماً در صفحه اول تیک **`Add Python to PATH`** را بزنید.
2. **نصب R برای ویندوز (اختیاری برای اجرای پکیج‌های R)**: از `https://cran.r-project.org/bin/windows/base/` نصب کنید. برنامه به‌طور خودکار `Rscript.exe` را پیدا می‌کند (یا می‌توانید مسیرش را در بخش `R Packages` وارد کنید).
3. **اجرای برنامه و آپدیت هوشمند**: فایل زیپ را اکسترکت کنید، وارد پوشه `conceptual_framework_lab` شوید و روی **`start_windows.bat`** دابل‌کلیک کنید. در اجراهای بعدی، مراحل انجام‌شده (`.venv` و پکیج‌های نصب‌شده) به‌صورت خودکار **رد (SKIP)** می‌شوند تا برنامه فوراً بالا بیاید.
4. **به‌روزرسانی نسخه قبلی بدون پاک شدن داده‌ها**: اگر نسخه جدیدتر ZIP را دانلود کردید، کافی است روی **`update_windows.bat`** دابل‌کلیک کنید و مسیر پوشه نصب قبلی را وارد کنید (یا فایل‌های ZIP جدید را روی پوشه قبلی اکسترکت کنید)؛ فقط کدهای برنامه آپدیت می‌شوند و **محیط `.venv`، پروژه‌ها و مدل‌های ذخیره‌شده (`data/projects`) و پکیج‌های نصب‌شده R (`data/r_libs`) کاملاً حفظ می‌شوند**! اگر مسیر پوشه جدیدی بدهید، از صفر نصب می‌کند.

### ۲. نصب پکیج‌های R با همان دستور دقیق محیط R
روی دکمه **`R Packages`** در بالای صفحه کلیک کنید و همان دستورات استاندارد R را اجرا کنید:
</div>

```r
install.packages("glmnet")
install.packages(c("ranger", "xgboost", "SuperLearner", "e1071"))
```

<div dir="rtl">

- پکیج‌ها داخل پوشه `data/r_libs` در کنار برنامه نصب می‌شوند و نیازی به دسترسی ادمین ویندوز ندارند.
- بلافاصله پس از نصب، یادگیرنده‌های متناظر R در مرحله ۴ فعال می‌شوند و حتی می‌توانید یادگیرنده سفارشی R خودتان را هم تعریف کنید.

### ۳. خلاصه مراحل ۵گانه برنامه
1. **مرحله ۱ (Datasets & Alignment)**: بارگذاری چند فایل `CSV / TSV / XLSX / JSON` یا سناریوهای آماده (`clinical_causal_sl`, `workplace_wellbeing`, `student_retention`) و بررسی هم‌پوشانی و انحراف توزیع بین دیتاست‌ها.
2. **مرحله ۲ (Multi-Machine Discovery)**: اجرای ۶ ماشین تحلیلی (تحلیل عاملی EFA/Promax، گراف همبستگی جزئی، کشف DAG علی، GBDT غیرخطی، میانجی‌گری/تعدیل‌گری، و اجماع بین دیتاست‌ها) برای تولید چارچوب اولیه `v1`.
3. **مرحله ۳ (Framework Studio)**: ویرایش گراف تعاملی، تغییر نقش سازه‌ها و شاخص‌ها، افزودن روابط علی/تعدیل‌گر/میانجی، و ذخیره‌سازی نسخه‌ها (`v1`, `v2`, ...).
4. **مرحله ۴ (Causal Super Learner & Model Lab)**:
   - تعریف **متغیر پاسخ ($Y$)** و **پیش‌بین‌ها ($W$)** و **مواجهه علی ($A$)** به دو صورت **کمی (Quantitative)** و **کیفی (Qualitative)**.
   - امکان **تغییر سطح مرجع (`Reference Level / relevel`)** برای تمام متغیرهای کیفی (پاسخ، تیمار و پیش‌بین‌ها).
   - **ممیزی داده‌های گم‌شده و حجم نمونه (Riley 2018 / Weberpals 2024)**: بررسی کفایت حجم نمونه، شیوع طبیعی پیامد (بدون SMOTE خودکار)، دسته‌های کم‌تعداد، و شاخص‌های مکانیزم داده‌های گم‌شده (ASMD، AUC گم‌شدگی، و $p$-value ارتباط با پیامد).
   - **تنظیم درصد تقسیم داده آموزش / آزمون (Train / Test Split %)**: امکان تغییر آزادانه درصد تقسیم داده (مثلاً `80/20`، `70/30` یا `100/0` برای Nested CV کامل) با تقسیم طبقه‌بندی‌شده (Stratified) و ارزیابی مدل قفل‌شده روی مجموعه Test دست‌نخورده همراه با بازه اطمینان ۹۵٪ بوت‌استرپ.
   - **مدیریت داده‌های گم‌شده بدون نشت داده (Outcome-Free & Fold-Isolated)**: پشتیبانی از **Gower k-NN** (پیش‌فرض برای متغیرهای کیفی+کمی)، **MICE زنجیره‌ای بدون پیامد**، **Random Forest (`missForestPredict`)**، **میانه/مد**، و نشانگرهای دودویی اختیاری داده‌های گم‌شده (`is_missing_*`).
   - **ساختار Nested CV تکراری + ارزیابی کالیبراسیون و DCA**: تعیین دقیق **تکرارها ($R$)**، **فولدهای بیرونی ($K_{\text{out}}$)** و **فولدهای درونی ($K_{\text{in}}$)**، انتخاب تابع زیان **Log-Loss** یا **Brier**، کالیبراسیون مجدد **Platt** درونی، نمودار **Calibration Curve** (عرض از مبدأ و شیب کالیبراسیون)، **Scaled Brier (IPA)**، **AUPRC**، **منحنی تصمیم‌گیری DCA (Net Benefit)**، جدول آستانه‌های عملیاتی (حساسیت/ویژگی/PPV/NPV/نرخ هشدار)، و **اهمیت متغیرها به‌صورت گروهی (Grouped Permutation Importance)**.
   - **تفسیر علی (Causal Super Learner)**: انتخاب خودکار مجموعه مخدوش‌گرهای مجاز از روی گراف DAG (با حذف خودکار میانجی‌ها و تصادم‌گرها) و محاسبه **G-Computation ATE**، **TMLE ATE** (به‌همراه Risk Ratio / Odds Ratio برای پاسخ دودویی) و **DML** برای مواجهه کمی.
   - **ذخیره، مقایسه و ترکیب مدل‌ها**: اجرای یادگیرنده‌های داخلی (GLM, Ridge, Lasso, Elastic Net, Random Forest, XGBoost GBDT) و یادگیرنده‌های R، ذخیره نتایج، مقایسه آماری بین فولدها، و ترکیب مدل‌های ذخیره‌شده با وزن‌های بهینه Super Learner.
5. **مرحله ۵ (Diagnostics & Fix Studio)**: محاسبه امتیاز سودمندی (`0–100 Usefulness Score`)، فهرست نقاط قوت و ضعف، اعمال اصلاحات پیشنهادی با یک کلیک برای ساخت نسخه بهتر، و خروجی Markdown / JSON.

### ۴. اجرای تست‌ها و عیب‌یابی
</div>

```bash
cd conceptual_framework_lab
python3 -m unittest discover -s tests -v
```

<div dir="rtl">

- اگر ویندوز هنگام اجرای `start_windows.bat` هشدار SmartScreen داد، روی **More info** و سپس **Run anyway** بزنید.
- برای تغییر پورت از دستور `.venv\Scripts\python.exe run.py --port 9000 --open-browser` استفاده کنید.

</div>
