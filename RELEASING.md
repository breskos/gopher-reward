# Releasing gopher-reward

Every step of a release, in order, with the commands. Work follows the [roadmap](ROADMAP.md) one minor version at a time: while version X.Y.0 is being built, its row in the roadmap overview says "in progress" and the [changelog](CHANGELOG.md) collects the changes under `## [X.Y.0] Unreleased`.

| Repository | Module | Tags |
| --- | --- | --- |
| [gopher-reward](https://github.com/breskos/gopher-reward) | `github.com/breskos/gopher-reward` (the only `go.mod`) | `vX.Y.0` |

gopher-reward depends on [gopher-learn](https://github.com/breskos/gopher-learn). If a release needs something new in gopher-learn, that gopher-learn version is released first (by its own [release process](https://github.com/breskos/gopher-learn/blob/master/RELEASING.md)), and `go.mod` requires the released version, never a pseudo-version of an untagged commit.

## 1. Before the release

Check every point on the feature branch (for example `feat/vX.Y-…`):

- [ ] Every requirement of the version's roadmap section is "done" (or moved to "Not in this release" with a reason).
- [ ] The changelog section lists every user-visible change under `### Added`, `### Changed` or `### Fixed`, and its first lines say whether the API changed ("No breaking API changes" or "Small API changes: …").
- [ ] Documentation: a guide in `docs/`, the README and the package docs describe the new behavior. Search the docs for statements the release made wrong.
- [ ] Every feature comes with a runnable example (`examples/…`, with a README whose output is current).
- [ ] `go.mod` requires a released version of gopher-learn:
  ```
  go list -m github.com/breskos/gopher-learn   # a tag such as v0.15.0
  go mod tidy && git diff --exit-code go.mod go.sum
  ```
- [ ] Checks pass locally:
  ```
  gofmt -l .                  # prints nothing
  make vet test lint
  go test -race -short ./...
  GOARCH=386 go test -short ./...          # on linux; macOS has no 386, use GOOS=linux GOARCH=386 go vet ./...
  CGO_ENABLED=0 go build ./...
  GOOS=js GOARCH=wasm go build ./...
  ```
- [ ] The quality tests reach the values in the roadmap and the guides (for algorithm changes: compare with the table in the guide).
- [ ] The examples print the stored outputs: `go run ./internal/cmd/examplesets -check -out ../gopher-reward-data/examples` reports `same` for every example.
- [ ] Every gate of the version has run on its confirmation seeds, and its result, met or not, is in [docs/gates.md](docs/gates.md).
- [ ] A changed or new saved format has a new version and stored files for its read test (`go test ./<package> -run Stored -count=1 -args -update-formats`); the stored files of earlier versions are unchanged (`git diff --stat -- '*/testdata/formats/'` shows only new files). See [docs/checkpoints.md](docs/checkpoints.md#stored-formats).

## Criteria for v1.0.0

v1.0.0 promises a stable API. It is released only when all of these hold; [docs/open-items.md](docs/open-items.md) tracks them.

1. **Dependency:** `go.mod` requires a tagged gopher-learn release, not a pseudo-version.
2. **Scope:** every version of the roadmap up to v0.37 is done or moved out of 1.0 with a reason in the roadmap.
3. **API review:** every exported name of every package is reviewed once for naming, error behaviour and the zero value; the review's changes are in the changelog of the last 0.x version, so that 1.0 itself adds no break.
4. **Gates:** the gates of the main learners (PPO, A2C, TRPO, DQN, SAC, TD3) have run under method 2 of [docs/gates.md](docs/gates.md), on ten confirmation seeds; every gate is met or its guide says plainly what does not work.
5. **Quality:** every package other than the examples has 95 % coverage in short mode; the race detector, the 32-bit tests, vet and the linter pass; the examples print their stored outputs.
6. **CI:** the CI runs on every pull request and passes on `main`.
7. **Documentation:** every package has a guide; the status table of the [roadmap](ROADMAP.md#status-what-works-today-and-what-does-not-yet) says what works and what does not; nothing in the docs contradicts a measured result.
8. **Persistence:** every saved format (agents, checkpoints, statistics, logs) carries a version, is checked on read, and the 1.0 readers load the files of the last 0.x version.

## 2. Feature pull request

```
git push -u origin feat/vX.Y-…
gh pr create --base main --title "vX.Y: <theme>" --body "<what, results, API changes>"
gh pr checks --watch          # every check must pass
gh pr merge --merge --delete-branch
git switch main && git pull
```

Merge with a merge commit, never squash: the feature commits stay in the history.

## 3. Release pull request

```
git switch -c release/vX.Y.0
```

- `CHANGELOG.md`: `## [X.Y.0] Unreleased` becomes `## [X.Y.0] YYYY-MM-DD` (today).
- `ROADMAP.md`: the version's row in the overview says "released"; the next version, if it starts now, says "in progress".

```
git commit -am ":bookmark: release vX.Y.0"
git push -u origin release/vX.Y.0
gh pr create --base main --title ":bookmark: release vX.Y.0" --body "Changelog date and roadmap status for vX.Y.0."
gh pr checks --watch
gh pr merge --merge --delete-branch
git switch main && git pull
```

## 4. Tag

Tag the merge commit of the release pull request (the head of `main` after step 3) with an annotated tag and push only that tag:

```
git tag -a vX.Y.0 -m "vX.Y.0: <theme>" <merge commit>
git push origin refs/tags/vX.Y.0
```

Published tags are never moved or deleted: the Go module proxy and the checksum database keep their content forever. A mistake gets a new patch version (vX.Y.1). If two versions are finished at the same time, release the older one first, so its tag does not contain the newer one.

## 5. Go module proxy and pkg.go.dev

The repository must be public before the first release: the proxy and pkg.go.dev cannot read a private one.

Ask the proxy for the new version; this also makes [pkg.go.dev](https://pkg.go.dev/github.com/breskos/gopher-reward) show it within minutes:

```
GOPROXY=https://proxy.golang.org go list -m github.com/breskos/gopher-reward@vX.Y.0
curl -s https://sum.golang.org/lookup/github.com/breskos/gopher-reward@vX.Y.0 | head -2   # in the checksum database
```

Once the `gopher-reward` command exists (v0.8.0), check that `go install` gets the release and that the command reports it:

```
cd "$(mktemp -d)" && GOBIN=$PWD go install github.com/breskos/gopher-reward/cmd/gopher-reward@vX.Y.0 && ./gopher-reward version
```

`@latest` points to the new version as soon as the proxy has it.

## 6. Announcements

1. **GitHub release** (notifies everyone who watches the repository's releases). Create it from the tag, titled `vX.Y.0 — <theme>`, with the version's changelog section as its notes, marked as the latest release:
   ```
   awk '/^## \[X.Y.0\]/{on=1; next} /^## \[/{on=0} on' CHANGELOG.md > notes.md
   gh release create vX.Y.0 --verify-tag --title "vX.Y.0 — <theme>" --notes-file notes.md --latest
   ```
   The notes start with the sentence that names the theme and links the guide; links are relative to the repository, so they work on the release page.
2. **pkg.go.dev** shows the version and its docs after step 5; open the page and check it.
3. **README and roadmap** on `main`: the feature list names the new features (done in the feature pull request), and the roadmap overview says "released" (done in the release pull request).
4. **Optional, by the maintainer in person:** a post in the Go community (for example r/golang, the Gophers Slack or a submission to Golang Weekly), linking the GitHub release. These posts are not part of the steps above and are never made by tools or agents.

## 7. After the release

- Check the release page, the tag on `main`, pkg.go.dev and, once the command exists, `go install …@latest`.
- Delete merged branches locally: `git branch -d feat/vX.Y-… release/vX.Y.0`.
- Start the next version: its roadmap row says "in progress" and the changelog gets a new `## [X.Y+1.0] Unreleased` section with the first change.
