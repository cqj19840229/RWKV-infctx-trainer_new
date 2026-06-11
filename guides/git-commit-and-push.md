# 提交与推送说明

本文档用于本项目的日常代码提交。当前约定只使用一个分支，不额外创建功能分支。

## 分支约定

- 统一在当前唯一分支上开发与提交。
- 不额外创建 `feature`、`dev`、`test` 等分支。
- 提交前先确认 `.gitignore` 已排除本地不提交内容，如 `.idea/`、`.vscode/`、`output/`、`data/`。

## 提交流程

在项目根目录 `C:\medical\RWKV-infctx-trainer_new` 执行：

```powershell
git status
git add .
git commit -m "你的提交说明"
```

提交说明建议简洁明确，例如：

```powershell
git commit -m "更新 .gitignore 并补充提交说明文档"
```

## 推送到服务器

首次推送时，先确认远程仓库已经配置完成：

```powershell
git remote -v
```

如果远程已存在，直接推送当前分支：

```powershell
git push origin HEAD
```

如果需要建立上游跟踪关系，可使用：

```powershell
git push -u origin HEAD
```

后续继续提交后，通常执行下面这条即可：

```powershell
git push
```

## 提交前检查

- 用 `git status` 确认本次改动是否正确。
- 避免把数据、输出文件、IDE 配置提交到仓库。
- 提交信息尽量描述清楚本次修改内容。

## 常用命令

```powershell
git status
git add .
git commit -m "本次修改说明"
git push
```
