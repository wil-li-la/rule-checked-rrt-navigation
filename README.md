# 會檢查規則的室內機器人路徑規劃（RRT + SHACL）

給機器人一句「去冰箱旁邊」，它在公寓的 3D 掃描裡找到冰箱、選一個停得下的位置，再規劃一條不撞家具、不闖禁區、也不貼近人的路。

<img src="figures/route.png" width="560" alt="公寓俯視圖：紅線是 RRT 從起點走到爐台的路徑，藍色虛線是 A* 參考路徑，灰線是被規則擋下的線段">

*測試案例 tc_01「去爐台」。淺色小點是掃描到的牆和家具。粉紅色是不能進的區域，綠色區域因為目標在裡面所以可以進，紫色是人周圍的個人空間。*

**English summary.** Given a goal such as "refrigerator", this planner finds the object in a labelled 3D scan of an apartment, picks a parking spot next to it, and grows an RRT path whose every segment must pass three rules written in SHACL, a constraint language for graph data. Driven in the Habitat simulator, 49 of 50 runs (10 scenarios, 5 random seeds) passed all four checks of the course verifier; the one failure was a single collision. In a later planning-only test over 30 seeds the RRT always found a path, but the paths were on average 24% longer than an A* reference, and the A* search itself was faster on this small map. This was a course assignment: the scan, the scenarios, the interfaces and the verifier come from the course and are not included here.

| 結果 | 數字 | 怎麼量的 |
|---|---|---|
| 在模擬器裡走完全程 | 49/50 次通過 | 10 個案例 × 5 個隨機種子，課程的驗證程式在 Habitat 模擬器裡實際開一遍 |
| 找到路徑 | 300/300 次 | 10 個案例 × 30 個種子，只規劃，沒有進模擬器 |
| 路徑長度 | 平均比 A* 參考路徑長 24%，最差 2.11 倍 | 同一張地圖、同樣三條規則、同一個目標點 |
| 每次規劃時間 | 中位數 0.68 秒，最久 7.88 秒 | Apple Silicon Mac，單執行緒 CPU 時間 |

## 這是什麼、哪些是我做的

這是陽明交通大學 Physical AI 課程（2026 秋季）的作業二。作業指定要用 RRT、RDF 和 SHACL，也指定了三條規則的定義。

| 我寫的（在這個 repo） | 課程提供的（不在這個 repo） |
|---|---|
| 點雲怎麼過濾成地圖：`planner/map_filter.py` | 公寓的語意點雲 |
| 目標停在哪裡、RRT 搜尋、寫紀錄：`planner/rrt.py` | 10 個測試案例（起點、目標、禁區、人的位置） |
| 線段有沒有進禁區或個人空間：`planner/geometry.py` | 座標轉換和讀檔的輔助程式 |
| 三條規則的 SHACL 寫法：`ontology/rules.ttl` | RDF 的詞彙表 |
| 檢查和實驗：`tools/`、`tests/` | 在 Habitat 裡開車的驗證程式 |

程式是和 AI 一起寫的：原始 git 紀錄的 23 個 commit 裡有 22 個把 Claude 標為共同作者，包含規劃器和規則的每一個 commit。這個公開版本也由 Claude 整理：把我的程式從課程的起始檔案拆出來、補上 `tools/benchmark.py`（A* 比較和 30 個種子的測試）與兩個測試。拆檔前後用種子 0 跑 10 個案例，輸出的紀錄逐位元組相同。

## 怎麼運作

```mermaid
flowchart LR
  A[語意點雲<br/>126,700 點] --> B[2D 地圖<br/>40,949 點]
  B --> C[選停車點]
  C --> D[RRT 提出一段<br/>0.35 m 的線段]
  D --> E[量測：離障礙物多遠、<br/>進了哪些禁區和個人空間]
  E --> F{SHACL<br/>三條規則}
  F -->|通過| G[加入搜尋樹]
  F -->|不通過| H[留在紀錄裡，不使用]
  G --> D
  H --> D
  G -->|到達目標| I[輸出路徑和完整紀錄]
```

- **語意點雲**：每個點除了位置，還用顏色標出它屬於哪種物品（冰箱、門、地毯等）。
- **RRT**（rapidly-exploring random tree，快速探索隨機樹）：從起點開始，隨機往空地伸出短線段，像樹一樣長大，直到碰到目標。
- **RDF**：把事實寫成「主詞、關係、受詞」的圖資料格式，例如「線段 12、進入、廚房區」。
- **SHACL**：W3C 訂的語言，用來寫「這種圖資料必須符合什麼條件」。這裡的條件就是下面三條。

| 規則 | 內容 |
|---|---|
| F1 | 線段離障礙物至少 0.25 m |
| F2 | 只有目標在裡面的禁區才能進 |
| F3 | 不能進任何人的個人空間（以人為中心的蛋形範圍，前後長度不同） |

F1 的 0.25 m 是機器人半徑 0.10 m 加上 0.15 m 餘量，因為 2D 地圖只是近似。

### 選停車點比搜尋更難

「去冰箱」要先變成地圖上的一個座標。開發過程有七個版本，失敗的原因幾乎都在地圖和目標點，不在 RRT：

![七個版本通過的案例數：8、6、9、8、7、9、10](figures/rounds.png)

最後的做法是：取這種物品最大的一群點，把外殼的縫補起來，再從「離物品 0.25 到 0.6 m、照規則走得到、周圍夠寬」的格子裡選最靠近物品中心的一格。

![以冰箱為例的四個步驟：找出點群、補縫、標出可以停的範圍、選目標點](figures/goal_steps.png)

*掃描只看得到表面，所以冰箱內部在地圖上是空的。第 2 版和第 4 版都把目標放進冰箱裡。*

## 結果

### 在模擬器裡開一遍

課程的驗證程式檢查四件事：紀錄格式正確、每段路都符合規則、開完全程零碰撞、停在目標 1 m 以內。

| 種子 | 通過 | 失敗的案例 |
|---|---|---|
| 0、1、2、4 | 各 10/10 | 無 |
| 3 | 9/10 | tc_02 在餐椅旁擦撞 1 次。地圖說那裡有 0.32 m 空間，模擬器說不能走 |

![種子 0 的十條路徑，全部通過](figures/ten_routes.png)

*種子 0 的十個案例，機器人停在離目標 0.19 到 0.52 m 的地方。紅線是路徑，青色點是起點，灰線是被擋下的線段。*

**怎麼看這個 10/10**：十個案例是課程出的，我也是看著這十個案例的結果（種子 0）改了七版，所以它代表「這間公寓的這十題解出來了」，不代表換一間房子也行。這裡沒有別的場景的測試。

### 和 A* 比

A* 是在格子地圖上找最短路的經典方法。這裡讓它走同一張地圖、遵守同樣三條規則、到同一個目標點，再把轉角拉直，當作「接近最短」的參考。

| 案例 | 目標 | RRT 平均長度（最短到最長） | A* 參考 | RRT ÷ A* | RRT 時間中位數（最久） | A* 時間 |
|---|---|---|---|---|---|---|
| tc_01 | 爐台 | 16.56 m（15.16 到 18.43） | 13.12 m | 1.26 | 0.71 s（1.39） | 0.08 s |
| tc_02 | 樓梯 | 19.72 m（18.28 到 22.54） | 16.44 m | 1.20 | 0.87 s（2.06） | 0.09 s |
| tc_03 | 書桌 | 9.30 m（7.70 到 14.42） | 6.84 m | 1.36 | 1.00 s（4.42） | 0.04 s |
| tc_04 | 燈 | 10.24 m（8.95 到 16.40） | 8.30 m | 1.23 | 0.48 s（3.74） | 0.04 s |
| tc_05 | 冰箱 | 10.69 m（9.69 到 11.90） | 8.73 m | 1.22 | 0.65 s（1.05） | 0.07 s |
| tc_06 | 沙發 | 11.46 m（10.56 到 12.40） | 9.51 m | 1.20 | 0.57 s（1.22） | 0.04 s |
| tc_07 | 地毯 | 14.32 m（13.25 到 15.68） | 12.14 m | 1.18 | 2.23 s（7.88） | 0.06 s |
| tc_08 | 架子 | 11.22 m（9.89 到 14.54） | 8.60 m | 1.30 | 0.80 s（3.75） | 0.05 s |
| tc_09 | 門 | 10.60 m（9.50 到 12.78） | 8.57 m | 1.24 | 0.58 s（1.97） | 0.04 s |
| tc_10 | 椅子 | 2.07 m（1.75 到 3.45） | 1.72 m | 1.20 | 0.27 s（0.94） | 0.01 s |

30 個種子，300 次都找到路。在這種小型 2D 地圖上，A* 的路更短，搜尋也更快。用 RRT 是作業的規定，不是比較後的選擇。

兩個時間不能直接相除：RRT 的時間包含建地圖、選目標和 SHACL 檢查，A* 只算搜尋。A* 路徑會貼著 0.25 m 的下限走，也沒有放進模擬器開過，所以不能說它開起來比較安全。

### 用 SHACL 的代價和好處

- **代價**：每次檢查約 0.8 毫秒，占全部規劃時間的 49%。
- **好處**：規則是一個獨立的檔案，不用讀規劃程式就能看懂，改 0.25 m 這個數字也只要動這個檔案。每一條被擋下的線段都連同量測值留在紀錄裡，可以回頭查它違反哪一條。
- **還沒做到的**：選停車點時也要遵守 F2 和 F3，那一段是用 Python 另外寫的。所以改這兩條規則時，兩邊要一起改。
- **老實說**：只有三條簡單規則時，普通的 Python `if` 就夠了。程式裡同時有一份 Python 版的判斷，在模擬器測過的 50 次規劃裡和 SHACL 的結論沒有一次不同。

![tc_01 裡三條被擋下的線段，各違反一條規則](figures/edge_checks.png)

### 規則讓目標到不了時

選目標時就會先確認「照規則走得到」。`tests/test_unreachable.py` 用一個禁區把起點圍住，規劃器在 1 秒左右回報沒有可用的目標，並寫下沒有路徑的紀錄，不會一直搜尋。如果目標走得到但通道很窄，RRT 最多試 20,000 次就放棄。這個上限原本是 5,000，種子 4 的 tc_07 需要 5,218 次才找到路，所以調高。

### 步長和目標偏好

RRT 每次有一定機率直接朝目標伸（目標偏好）。每個設定跑 10 個案例 × 5 個種子，當時的上限是 5,000 次：

| 設定 | 找到路徑 | 平均嘗試線段數 | 平均路徑長度 |
|---|---|---|---|
| 步長 0.20 m | 49/50 | 947 | 11.70 m |
| **步長 0.35 m、偏好 0.15（採用）** | 49/50 | 500 | 11.48 m |
| 步長 0.60 m | 49/50 | 389 | 11.85 m |
| 偏好 0 | 50/50 | 542 | 11.85 m |
| 偏好 0.40 | 47/50 | 566 | 11.21 m |
| 偏好 0.80 | 43/50 | 1,547 | 11.52 m |

偏好太高時，樹會一直撞同一面牆。0 到 0.15 之間的差別很小，這份資料不足以說 0.15 比 0 好。嘗試數和長度只平均有找到路的那幾次。

## 已知限制

- **地圖和模擬器不完全一致。** 在還沒有補家具外殼的那一版地圖上，標為可走的格子有 2.21% 在模擬器裡不能走：大多是一塊完全沒有掃描點的區域，其餘貼著家具邊緣。唯一的碰撞就發生在這種地方。最終版的地圖沒有重做這項比較。

  ![地圖和模擬器的差異，紅色是地圖說可走但模擬器說不行的格子](figures/map_vs_navmesh_annotated.png)

- **離障礙物的距離是取樣量的。** 程式沿線段每 1 cm 量一次。改用 0.05 cm 重量，1,948 條接受的線段中有 3 條其實略小於 0.25 m（最小 0.240 m），其中 1 條在最終路徑上（`tools/check_geometry.py` 會列出來）。取樣數也會受浮點數捨入影響：在 Python 3.11 重跑種子 0，路徑和每條線段的取捨都和當初的紀錄一樣，但 5,359 條線段裡有 5 條的距離值不同（最多差 1.2 cm）。
- **沒有平滑化。** 路徑有不必要的彎折，也沒有考慮機器人的轉彎能力。
- **一切都是靜止的。** 人不會動，地圖不會更新，機器人知道自己的精確位置。沒有在真的機器人上跑過。
- **參數是為這間公寓調的**，例如高度範圍和要補外殼的家具種類。

## 自己跑

需要 Python 3.11，不需要 GPU。課程的檔案沒有放在這裡，要另外下載：

```bash
# 在這個 repo 的上一層資料夾
git clone https://github.com/HCIS-Lab/physicalai26-hw.git
git -C physicalai26-hw checkout 9ec6d29

# 在這個 repo 裡
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python planner/run.py             # 十個案例，約 12 秒，寫到 output/
.venv/bin/python tools/check_geometry.py    # 用另一種算法重查每條線段
.venv/bin/python tests/test_rules.py        # 11 條手寫線段，不需要課程檔案
.venv/bin/python tests/test_geometry.py     # 800 條隨機線段，不需要課程檔案
.venv/bin/python tests/test_unreachable.py  # 目標到不了的情況
.venv/bin/python tools/benchmark.py --seeds 30   # 約 5 分鐘
.venv/bin/python tools/make_figures.py      # 重畫 README 的圖
```

課程檔案放在別處時，把環境變數 `COURSE_HW2` 設成它的 `hw2/` 資料夾。

在模擬器裡開一遍需要 Habitat-Sim 和 Replica 場景，照課程 repo 的說明安裝後，在它的 `hw2/` 裡執行：

```bash
pixi run -e habitat python part2_verification/main.py --no-draw \
  --part1-output <這個 repo>/output --rules <這個 repo>/ontology/rules.ttl
```

這一步和 `tools/map_vs_navmesh.py` 在整理成公開版後還沒有重跑。上面的模擬器結果來自 2026 年 11 月的紀錄，放在 `experiments/`。

## 資料夾

| 位置 | 內容 |
|---|---|
| `planner/` | 規劃器。從 `run.py` 開始看，主要邏輯在 `rrt.py` |
| `ontology/rules.ttl` | 三條規則 |
| `tests/`、`tools/` | 測試、實驗和畫圖 |
| `experiments/` | 原始紀錄。檔名裡的 part1 是規劃器，part2 是課程的驗證程式 |

## 來源

- 作業、起始程式、點雲、測試案例和驗證程式：[HCIS-Lab/physicalai26-hw](https://github.com/HCIS-Lab/physicalai26-hw)，commit `9ec6d29`。
- 公寓場景：[Replica Dataset](https://github.com/facebookresearch/Replica-Dataset) 的 `apartment_0`。它的條款只允許非商業的研究或教育用途。這裡的圖由這份掃描產生，沒有附上掃描資料。
- 模擬器：[Habitat-Sim](https://github.com/facebookresearch/habitat-sim)。
- 方法：S. M. LaValle, *Rapidly-Exploring Random Trees: A New Tool for Path Planning*, 1998；[SHACL, W3C Recommendation](https://www.w3.org/TR/shacl/)。
