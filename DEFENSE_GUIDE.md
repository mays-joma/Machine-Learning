# دليل المناقشة العملية (Individual practical defense)

كل واحد منكم لازم يقدر يتنبأ بأثر تغيير يختاره الدكتور، يعدّل الكود، يشغّله، ويشرح النتيجة. هاي أهم السيناريوهات مع النتائج اللي طلعت عندنا.

## 1) تغيير K في KNN
- `K_GRID` في `src/models.py`، أو جرّب مباشرة: `KNNScratch(k=1)`.
- المتوقع: K صغير ← overfitting (k=1: train AUC 0.998 / val 0.647). K كبير ← النموذج أبسط (k=201: train 0.840 ≈ val 0.837). الأفضل تقريباً k≈81-101.
- السبب: K=1 يحفظ ضجيج التدريب (high variance)، K كبير يصير تصويت الأغلبية (high bias).

## 2) عمق الشجرة (max_depth)
- `DecisionTreeClassifier(max_depth=...)`. depth=1: train=val=0.729 (underfitting). depth=5: val 0.829 (الأفضل). depth=20: train 1.000 / val 0.658 (overfitting).

## 3) حذف ميزة (مثلاً Contract أو TotalCharges)
- `make_pipeline(model, drop_cols=("Contract",))` ثم `cross_val_score`. توقّع: حذف Contract (أقوى ميزة) ينزّل AUC بشكل واضح؛ حذف TotalCharges ينزّل شوي (0.846 ← 0.845، cost 0.423 ← 0.431) لأن tenure×MonthlyCharges بتعوض جزء منها.

## 4) تغيير الـ threshold
- في `results/cost_sensitivity.csv` وفي `src/common.py::best_threshold`. threshold=0.5 ← recall 0.55، cost 0.67. threshold=0.17 ← recall 0.90، cost 0.43، لكن precision 0.45. رفع الـ threshold = أقل FP وأكثر FN.
- لماذا 0.17؟ تكلفة FN=5 وFP=1 ← العتبة المثالية 1/(1+5)=0.167 لو الاحتمالات معايرة.

## 5) تتبّع تنبؤ KNN يدوياً
- `python -m src.trace_prediction <رقم_صف_الاختبار> <k>` يطبع الجيران، المسافات، التصويت. المسافة: sqrt(Σ(a_i-b_i)²) على البيانات بعد الـ scaling والـ one-hot. تأكدوا تقدروا تحسبوا مسافة وحدة بالآلة الحاسبة وتشرحوا التصويت (مثال: k=5، 3 جيران churn و2 لا ← P=0.6 ← churn).
- أسئلة متوقعة: ليش نعمل scaling قبل الحساب؟ شو يصير لو التعادل؟ (argsort stable ← أقل index أولاً؛ k فردي بيمنع تعادل التصويت).

## 6) تعديل الكود المكتوب من الصفر
- `src/knn_scratch.py`: `_distances` (الصيغة ||a||²+||b||²-2a·b)، `_neighbours` (argsort)، `predict_proba` (نسبة الأصوات). جرّبوا تغيير المسافة إلى Manhattan (`np.abs(A[:,None]-X).sum(2)` على دفعات صغيرة) وقارنوا.

## أسئلة مفاهيمية جاهزة
- ليش الـ accuracy مو كافية؟ (الـ baseline "ما في churn" accuracy 73.5% بدون أي فائدة.)
- ليش الاختيار والـ scaling داخل الـ pipeline؟ (لمنع data leakage؛ التجربة: 0.674 مقابل 0.450 على ضجيج صرف.)
- ليش LR أفضل من RF هنا؟ (متعادلين بالـ validation cost؛ اخترنا الأبسط. لكن LR أضعف عند missing values.)
- محدودية المعايرة؟ (تحقّقنا منها على hold-out واحد فقط، وتنهار تحت distribution shift.)
- ليش اخترتم هالـ dataset؟ ما هو القرار والتكلفة؟ مين المستخدم؟ (الأقسام 1 في التقرير.)

## قبل المناقشة - لازم تعملوا
1. شغّلوا `python run_all.py` على جهازكم وتأكدوا إن النتائج نفسها (seed ثابت).
2. غيّروا الأسماء/الأرقام الجامعية في التقرير و`CONTRIBUTIONS.md`، وكمّلوا `AI_DISCLOSURE.md` بأي تعديل عملتوه.
3. اشتغلوا Git commits حقيقية من هلأ (كل واحد من حسابه) - تاريخ الـ commits جزء من التقييم.
