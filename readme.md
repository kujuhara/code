# code

## 集計CSVの分析と次回予測

`kaiseki_data.py` は東京の `kaiseki_集計t.csv` を円盤ごとに集計し、
各円盤の次回あたり数字をニューラルネットで試験的に予測する。

```bash
python kaiseki_data.py
```

初期角度・最終角度・回転量・前回からの角度差、数字ごとの出現回数を表示する。
学習では角度をsin/cosに変換し、今回と前回の既知のあたり数字も使う。
予測対象と同じ回の「あたり数字角度」や当たり数字から計算された差分は、
答えが入力に漏れるため特徴量から除外している。抽せん番号が連続しない行は、
「次回」の学習ペアにしない。

時系列の後半を検証用に取り分け、最多数字を選ぶ基準との正解率や交差エントロピーを表示する。
検証データで過学習を抑えた後、予測用モデルは利用できる全データで学習する。
epochごとの損失を確認でき、`--epochs`、`--learning-rate`、`--hidden-size`で
学習条件を変更できる。

学習済み重みは `kaiseki_data.db` の `neural_model_state` に保存され、
次回実行時の初期値として再利用される。検証値を含む実行記録は
`neural_training_runs` に追記される。重みを初期状態に戻して比較するときは
`--reset-models` を付ける（実行記録は残る）。標本数は円盤あたり数十件のため、
現状の予測は実験用で、当せんを保証するものではない。

## 円盤角度の解析

音声認識で「ナンバーズ3・4」が「ナンバー3・4」や「ナンパーズ3・4」と
記録された場合も認識する。結果発表で「3の抽選数字」のようにゲーム名の
一部が欠けた場合も、該当するゲームの発表として認識する。

- `PIC/`: 円盤画像。赤丸は中心、青線は初期の0、紫線は最終の0、
  赤線はあたり数字の方向。角度は画像の右向きを0度とする時計回り。
  E画像のファイル名は「あたり時の0の角度(あたり数字の角度):[数字]」。
  再解析時は旧形式を含む同じ解析用ファイル名の画像を置き換える。
- `angle.txt`: 各円盤の初期・最終・あたり角度とあたり数字。
- `kaiseki_集計t.csv`（東京）・`kaiseki_集計o.csv`（大阪）:
  円盤修理後の7080回以降の `angle.txt` を会場別に集約したCSV形式のファイル。
  ゲーム・円盤番号ごとにまとめ、それぞれ回数の昇順に並べる。
  `kaiseki_angle.py` で各回の解析後に自動更新する。単独で再作成する場合は
  `kaiseki_data_make.py` を実行する。ディスクNOは `NUM3-2` のように
  ゲーム名と円盤番号で区別する。角度の差は次の4項目で、引き算の結果を
  0〜359度に変換する（例: −98度は262度）。
  - 今回初期角度-前回最終角度（前回からの変化）
  - 最終角度-初期角度（回転させた角度）
  - あたり角度-最終角度、あたり角度-初期角度（矢を放つタイミング）
  `DISK/` には東京分の各円盤のあたり後画像を抽せん回順に並べて保存する。
  1枚あたり最大5列×4行で、`Disk_x_0.jpg` から連番で保存する。
  立会者名1・2は `kaiseki.db` の `audio_analysis` の音声認識結果をそのまま
  出力する（表記ゆれがある。認識できない場合は `UNK`）。
  前回の最終角度は同じ会場・ゲーム・円盤の直前の回を参照する。
  大阪の開始時は前回なし、東京に戻ったときは連続する大阪の回を遡って
  直前の東京を参照する。  途中の回の `angle.txt` がない場合や7080回より前は前回を不明とする。
  元の角度が `UNK` または前回が不明な差分は `UNK`。
  最終角度の再抽せん回数は集計の角度には含めない。
- `kaiseki.txt`: 音声解析の立会人2名と、前回・今回の円盤角度。
  大阪の前回が東京の場合は前回分を参照しない。東京に戻った場合は、
  連続する大阪の回を遡り、直前の東京の回を参照する。
  その回の `angle.txt`、なければ既存DBの測定値を使用する。
  会場や測定値が不明な場合は遡らず、記録がない値は `UNK`。
  差は集計と同じ4項目を、同じく0〜359度で記録する。

やり直した円盤は、最終角度の数字の直後に `（２）` のように元の抽せんを
含む抽せん回数を記録する。画像ファイル名には回数を付けない。
音声認識でやり直しを検出しても対象円盤を特定できない場合は解析を中断するため、
`kaiseki.db` の `audio_analysis.transcript_json` を確認・修正する。

東京会場では0に加えて少なくとも2個の数字の並びが一致した場合に0位置を採用する。
抽せん後の0位置を認識できない場合は、円盤が静止している前後の画像を確認する。
確認できなければ角度は `UNK` とする。当選数字の予測位置もOCRで参考確認するが、
これは矢の位置の独立した確認ではない。判読できない場合は画像を確認する。

sshでgithubとつなぐため
ssh-keygen -t キー -C "github"　　キーはアルファベットで何でもいいと思う。
ファイル名（/home/XXXX/.ssh/id_キー）でいいか確認で、enter
パスフレーズで、enter（確認でもenter）

cat ~/.ssh/id_キー.pubで表示された一行を、コピーして、
github内のsettingを選択。
左のSSH and GPG keysをクリック
New SSH keyのボタンをクリック
titleも適当、Authentication Keyを選択されたまま、Keyの項目に、ペーストする。
Add SSH keyのボタンで登録。

Authentication keysの項目に、タイトル、SHA???：？？？？など書かれてある登録内容が表示されればOK

接続ができることの確認は、
ssh -T git@github.comで、
Hi kujuhara! You've successfully authenticated, but GitHub does not provide shell access.
というように、表示されれば、OK

で、接続するためのCLIは、
/home/XXXX/codeに移動してから、

git remote -vで接続されていないことを確認してから、
git init
git clone git@github.com:kujuhara/code.git
以下のような反応があると思う。
Reinitialized existing Git repository in /home/XXXX/code/.git/

とりあえず、
git clone git@github.com:kujuhara/code.git
とすると、
Cloning into 'code'...
warning: You appear to have cloned an empty repository.
と、帰ってきた。

このファイルを作成して、（nano readme.md）
'# code'とだけ書き込んだ。

git add readme.md 
git commit -m "first commit"
[code eca1fee] first commit
 1 file changed, 2 insertions(+)
 create mode 100644 readme.md
こんな漢字で、コミットできた。

ここからが、よくわかってない。
git branch -M main
git remote -v
git remote add origin git@github.com:kujuhara/code.git
（なんでクローンした内容を、また書くの？この意味がよくわかってない。）
git push -u origin main

Enumerating objects: 49, done.
Counting objects: 100% (49/49), done.
Delta compression using up to 4 threads
Compressing objects: 100% (47/47), done.
Writing objects: 100% (49/49), 1.00 MiB | 5.26 MiB/s, done.
Total 49 (delta 11), reused 0 (delta 0), pack-reused 0 (from 0)
remote: Resolving deltas: 100% (11/11), done.
To github.com:kujuhara/code.git
 * [new branch]      main -> main
branch 'main' set up to track 'origin/main'.
これで、github側にアップロードされたことが確認できた。

なお、kaiseki_evidenceは、リンク先が表示されるようになっている。
データそのものだったので、SSDではなく、HDDに保存したかったので、
この様にしてみたが、githubにコピーされなくてよかったと思う。

/home/XXXX/code/code/.git　が出来上がってしまっていた。なぜ？
消して、改めて、CLIでgit commit -m "xxxx"そして、git pushしたら、反映した。

これをvs code側でできる？
できてた。最初できなかったのは何？わからん。

ctrl-,で設定画面を出して、検索で、git.postCommitCommandを書く。noneからpushに変更すると、
コミットした後、すぐに更新できるらしい。
。。。できたね。

cron.sh
--- 
#!/bin/bash
export DISPLAY=:0.0
export PATH=/home/kuzuhara/v/bin:/usr/local/bin:/usr/bin:/bin
/home/kuzuhara/v/bin/python3 /home/kuzuhara/code/daily_1.py >> /home/kuzuhara/code/daily_1.log 2>&1 &&
/home/kuzuhara/v/bin/python3 /home/kuzuhara/code/daily_2.py >> /home/kuzuhara/code/daily_2.log 2>&1 &&
/home/kuzuhara/v/bin/python3 /home/kuzuhara/code/daily_3.py >> /home/kuzuhara/code/daily_3.log 2>&1 &&
/home/kuzuhara/v/bin/python3 /home/kuzuhara/code/daily_rec.py >> /home/kuzuhara/code/daily_rec.log 2>&1 &&
sleep 1 &&
/home/kuzuhara/v/bin/python3 /home/kuzuhara/code/kaiseki_audio.py >> /home/kuzuhara/code/audio.log 2>&1
--- 

とりあえず、DAILY実行の説明を書いておきます。
daily_1.py : 
    ("numbers3.html", "https://www.mizuhobank.co.jp/takarakuji/check/numbers/numbers3/index.html", "ナンバーズ3"),
    ("numbers4.html", "https://www.mizuhobank.co.jp/takarakuji/check/numbers/numbers4/index.html", "ナンバーズ4"),
  の、WEBページから、当日の結果を収集して、HTMLファイルとして保存する。

daily_2.py :
  上記HTMLファイルから、num.dbのnum3/num4テーブルへ抽選結果を書き込む。

daily_3.py :
  PAGE_URL = "https://www.takarakuji-dream.jp/takarakuji/backnumber"
  ここから、num.dbのnum3/num4テーブルへ、動画URLを追記する。

daily_rec.py :
  DBから、URLを取得して、動画再生させながら、ffmpegで、1フレーム/s、AAC音声として、録画する。

音声解析は `kaiseki_audio.py`、角度解析は `kaiseki_angle.py 7070` のように
抽せん回を指定して実行する。どちらも引数を省略すると、番号が最も大きい動画を解析する。
結果は動画と同じフォルダに保存する。

--- 
kaiseki_angle.py :
  動画から、各円盤の初期画像、結果画像を取得し、それぞれの０のある角度として、初期角度、最終角度、そしてあたり数字の角度を求める。
  それぞれの角度とともに、立会人１，２の名前、そして、今回初期角度-前回最終角度、最終角度-初期角度
  あたり角度-最終角度、あたり角度-初期角度を、記録するようにした。


