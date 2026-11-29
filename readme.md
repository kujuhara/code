# code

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

