# bookrec: 읽은 책으로 다음 책 추천하기

좋아했던 책 몇 권을 고르면 다음에 읽을 책을 추천해 주는 오픈소스 추천 시스템입니다.
[Goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k) 데이터(책 1만 권, 독자 5.3만 명, 평점 598만 개)를 사용하고,
서로 다른 방식의 추천 모델 4개와 이를 섞는 앙상블을 하나의 패키지(`bookrec`)로 묶었습니다.

- **ItemKNN**: 같은 사람들이 비슷하게 평가한 책끼리 묶는 협업 필터링
- **Matrix Factorization**: 독자와 책을 100차원 벡터로 표현해 취향을 학습하는 협업 필터링
- **Content-based**: 태그, 저자, 제목이 비슷한 책을 찾는 방식 (평점이 거의 없는 새 책도 추천 가능)
- **Ensemble / Hybrid**: 위 모델들의 결과를 가중치로 섞는 방식

## 데모

![demo](images/demo.png)

`python app.py`로 실행하면 웹 화면이 열립니다. 좋아한 책을 검색해 고르고 모델을 선택하면 추천 목록과 표지가 나옵니다.
처음 보는 독자라도 고른 책만으로 추천하므로, 회원 데이터 없이 바로 쓸 수 있습니다.

## 사용한 패키지

| 패키지 | 버전 | 용도 |
|---|---|---|
| numpy | 2.5.3 | 행렬 계산 |
| pandas | 3.0.5 | 데이터 처리 |
| scipy | 1.18.1 | 희소 행렬 (평점 행렬의 99%가 빈칸이라 값이 있는 칸만 저장) |
| scikit-learn | 1.9.1 | TF-IDF, 코사인 유사도 |
| numba | 0.68.1 | MF 학습 반복문을 기계어로 컴파일 (30분 이상 → 약 1분) |
| matplotlib | 3.11.2 | 결과 그래프 |
| gradio | 6.32.0 | 웹 데모 |

- Python 3.13에서 테스트했습니다.

설치:

```
pip install -r requirements.txt
```

데이터(약 90MB)는 처음 실행할 때 Goodbooks-10k GitHub에서 `data/` 폴더로 자동으로 내려받습니다.

## 실행 방법

```
python app.py              # 웹 데모 (ItemKNN, Content-based, Hybrid). 첫 실행은 학습 때문에 약 30초
python app.py --mf         # MF와 3개 모델 앙상블까지 (첫 실행 약 2분 추가)

python evaluate.py                  # validation 평가 → results/results_val.csv, results_val.png
python evaluate.py --extra          # + "읽은 책 안에서" 평가 (아래 실험 결과 3)
python evaluate.py --split test     # test 평가 (설정을 validation으로 정한 뒤 한 번만)
python evaluate.py --cold           # 콜드스타트 평가 (새 책 상황)
```

코드에서 직접 쓸 수도 있습니다.

```python
from bookrec.data import download, load_ratings, load_books
from bookrec.models import ItemKNN, ContentBased, Hybrid

download()
ratings, books = load_ratings(), load_books()
model = Hybrid(ItemKNN().fit(ratings), ContentBased(books).fit(ratings), alpha=0.9)
print(model.recommend_from_books([2, 5], k=10))   # 좋아한 책의 book_id → 추천 book_id 10개
```

## 구성

```
seungsu/
├── app.py                 # 웹 데모 (Gradio)
├── evaluate.py            # 모든 모델과 앙상블을 평가해 results/에 저장
├── bookrec/               # 패키지
│   ├── data.py            # 데이터 다운로드, 태그 정리, 사용자별 80/10/10 분할, 콜드스타트 분할
│   ├── metrics.py         # RMSE, MAE, Precision@K, Recall@K, 읽은 책 안에서의 P@K와 nDCG
│   └── models/
│       ├── base.py        # 공통 인터페이스 (fit / predict / book_scores → recommend)
│       ├── baseline.py    # Popularity (비교 기준)
│       ├── knn.py         # ItemKNN
│       ├── mf.py          # Matrix Factorization (SGD + L2 정규화, numba)
│       ├── content.py     # Content-based (TF-IDF)
│       └── ensemble.py    # 가중 앙상블 / Hybrid
├── results/               # 평가 결과 표(csv)와 그래프(png)
└── images/demo.png
```

모든 모델이 같은 인터페이스를 따릅니다. 각 모델은 "좋아한 책 목록 → 모든 책의 점수"(`book_scores`)만 구현하면,
학습 데이터에 있는 독자 추천(`recommend`)과 새 독자 추천(`recommend_from_books`)을 공통 코드가 처리합니다.

## 실험 결과

**평가 방법**
- 독자마다 평점을 80/10/10으로 나눠 train, validation, test로 썼습니다(seed 42).
- 별점 예측은 숨긴 평점 5만 개로 RMSE와 MAE를 쟀습니다.
- 추천은 독자 2,000명에게 안 읽은 책 10권을 추천해서 쟀습니다. 숨긴 책 중 4점 이상 준 책을 맞히면 정답입니다(Precision@10, Recall@10).
- 앙상블 가중치는 validation에서 고르고, test에는 그 가중치를 그대로 썼습니다.

### 1. 전체 결과 (test)

![test](results/results_test.png)

| 모델 | RMSE ↓ | MAE ↓ | P@10 ↑ | R@10 ↑ |
|---|---|---|---|---|
| Popularity (기준) | 0.957 | 0.766 | 0.040 | 0.052 |
| ItemKNN | 0.842 | 0.617 | **0.140** | **0.185** |
| Matrix Factorization | 0.831 | 0.641 | 0.073 | 0.096 |
| Content-based | 0.833 | 0.640 | 0.088 | 0.118 |
| Hybrid (ItemKNN + Content, α=0.9) | 0.830 | 0.613 | 0.140 | 0.185 |
| Hybrid (MF + Content, α=0.9) | 0.825 | 0.637 | 0.081 | 0.107 |
| 앙상블 (KNN / MF / Content = 0.4 / 0.4 / 0.2) | **0.797** | **0.609** | 0.126 | 0.168 |

- **별점 예측**은 세 모델을 섞은 앙상블이 가장 좋았습니다(RMSE 0.797). 모델마다 틀리는 방향이 달라서 섞으면 오차가 서로 상쇄됩니다.
- **추천**은 ItemKNN이 가장 좋았습니다(P@10 0.140, 인기순의 3.5배). 다른 모델을 섞을수록 추천 정확도는 오히려 떨어졌습니다.
- 즉 "별점을 잘 맞히는 모델"과 "추천을 잘하는 모델"이 다릅니다.

### 2. 예상 별점 순으로 추천하면 안 되는 이유

처음에는 예상 별점이 높은 순으로 추천했는데, ItemKNN(P@10 0.010)과 MF(0.005) 모두 인기순(0.039)보다도 낮았습니다.
MF는 "읽은 사람은 극찬하지만 읽는 사람은 적은 책"을 정확히 높게 예측했지만, 대부분의 독자는 그 책을 읽지 않습니다.
그래서 모든 모델이 **좋아한 책들과의 유사도 합**으로 순위를 매기도록 바꿨습니다(Deshpande & Karypis, 2004).
이 과정은 원본 프로젝트(아래 참고 자료)에서 진행했고, 이 패키지는 그 결론을 반영한 버전입니다.

### 3. "읽은 책 안에서" 평가하면 결과가 뒤집힌다 (validation, 1,539명)

위 평가는 독자가 안 읽은 책을 추천하면 무조건 오답으로 셉니다. 비교를 위해 독자가 실제로 읽은 책만 후보로 두고
상위 5권을 골라 봤습니다(`python evaluate.py --extra`).
nDCG는 각 별점을 그 독자의 평소 평균과 비교해(z-score) 짜게 주는 독자의 5점을 더 크게 쳐 줍니다.

| 모델 | 순위 방식 | P@5 (읽은 책 안에서) | nDCG@5 (독자별 정규화) |
|---|---|---|---|
| 무작위 | - | 0.684 | 0.486 |
| 책 평균 별점 순 | - | 0.777 | 0.629 |
| ItemKNN | 예상 별점 | **0.814** | **0.699** |
| ItemKNN | 유사도 합 | 0.767 | 0.601 |
| MF | 예상 별점 | 0.804 | 0.674 |
| MF | 유사도 합 | 0.760 | 0.594 |
| Content-based | 예상 별점 | 0.805 | 0.691 |
| Content-based | 유사도 합 | 0.763 | 0.603 |

이미 읽은 책 중에서 고를 때는 **예상 별점 순**이 이기고, 안 읽은 책 전체에서 고를 때는 **유사도 합 순**이 이깁니다.
예상 별점은 "읽는다면 좋아할까"를, 유사도 합은 "읽고 좋아할까"를 맞히는 방식이라서입니다.
실제 서비스는 안 읽은 책을 골라 줘야 하므로 데모에서는 유사도 합 순을 씁니다.

### 4. 콜드스타트: 평점이 5개뿐인 새 책

평점이 100개 이상인 책 500권의 평점을 5개만 남기고 숨긴 뒤 평가했습니다(`python evaluate.py --cold`).

| 모델 | RMSE ↓ | P@10 ↑ | R@10 ↑ |
|---|---|---|---|
| ItemKNN | 1.030 | 0.000 | 0.000 |
| Matrix Factorization | 0.880 | 0.000 | 0.000 |
| Content-based | **0.826** | **0.042** | **0.114** |
| Hybrid (ItemKNN + Content, α=0.9) | 0.990 | 0.008 | 0.023 |
| 앙상블 (1/3씩) | 0.857 | 0.021 | 0.060 |

평점이 거의 없는 책은 협업 필터링(ItemKNN, MF)이 전혀 추천하지 못하고, 태그와 저자로 판단하는 Content-based만 추천합니다.
α=0.9 Hybrid는 Content 비중이 작아 거의 도움이 되지 않았고, Content 비중을 늘린 앙상블(1/3씩)이 더 나았습니다.
새 책이 많은 서비스라면 Content 비중을 높여야 합니다.

## 한계

- 실제 사용자 반응이 아니라 숨겨 둔 평점으로 평가한 오프라인 결과입니다. 독자가 좋아했을 책이라도 평점이 없으면 오답으로 셉니다.
- 평점에 날짜 정보가 없어 "과거로 학습해 미래를 맞히는" 시간 순 평가는 하지 못했습니다.
- 정확도만 쟀고 추천의 다양성이나 새로움은 재지 않았습니다.
- 데모의 표지 이미지는 Goodreads 서버에서 불러오므로 인터넷 연결이 필요합니다.

## 참고 자료

- **원본 프로젝트**: 이 패키지는 머신러닝 수업 팀 프로젝트 [Book-Recommendation-System](https://github.com/Seungsu228/Book-Recommendation-System)(Team 7: 최지민, 김진성, 홍승수)에서 출발했습니다.
  - `models/knn.py`, `models/mf.py`와 공통 인터페이스는 그 프로젝트에서 제가 작성한 코드를 가져와 정리했습니다.
  - 데이터 처리, Content-based, 앙상블, 평가 코드는 원본에서 팀원이 맡았던 부분으로, 이 프로젝트에서 직접 다시 작성했습니다.
  - "읽은 책 안에서" 평가와 3개 모델 앙상블은 원본 발표 이후 추가로 해 본 실험(보고서 부록)을 패키지에 넣은 것입니다.
- **데이터**: Zygmunt Zając (2017), [Goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k)
- **논문**
  - Sarwar et al. (2001), Item-based collaborative filtering recommendation algorithms, WWW. (이웃을 k개만 저장하는 ItemKNN)
  - Deshpande & Karypis (2004), Item-based top-N recommendation algorithms, ACM TOIS. (유사도 합으로 순위 매기기)
  - Koren, Bell & Volinsky (2009), Matrix factorization techniques for recommender systems, IEEE Computer. (bias가 있는 MF)
- **라이브러리 문서**: [scikit-learn TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html), [Numba](https://numba.readthedocs.io/), [Gradio](https://www.gradio.app/docs)
- **AI 도구**: 코드 작성과 정리에 Claude(Anthropic)의 도움을 받았습니다.
