# Releasing signed versions

Every release of Bark & Bake is a git tag `vX.Y.Z` signed with the release key.
The AUR package `bark-and-bake` builds from that tag and checks the signature, so an
unsigned or wrongly signed tag fails the build.

The release key belongs to the maintainer. Agents and scripts never create,
read, copy or use the private key or its passphrase; they only use the public
fingerprint.

## Release key

- Fingerprint: `<FULL_FINGERPRINT>`
- Public key: `KEYS.asc` at the top of this repository, on GitHub
  (`https://github.com/TheAssFoundation.gpg`) and on `keys.openpgp.org`.

## Cutting a release (maintainer)

```sh
git config user.signingkey <FULL_FINGERPRINT>
git config tag.gpgSign true
git tag -s vX.Y.Z -m "Bark & Bake X.Y.Z"
git verify-tag vX.Y.Z
git push origin vX.Y.Z
```

## AUR PKGBUILD

The AUR `PKGBUILD` is kept on the AUR, not in this repository. Switch its
source from the GitHub archive to the signed tag:

```sh

source=("$pkgname::git+$url.git#tag=v$pkgver?signed")
sha256sums=('SKIP')
validpgpkeys=('<FULL_FINGERPRINT>')
```

`?signed` makes makepkg run `git verify-tag` and reject a tag that is not signed
by a key in `validpgpkeys`. The checksum is `SKIP` because the source is a git
checkout; the signature on the tag (which pins the commit) replaces it.

In `prepare()`, `build()`, `check()` and `package()`, change the source directory from the archive directory (for example `"$pkgname-$pkgver"`) to `"$pkgname"`, and add `git` to `makedepends`.

## Checks before publishing

```sh
gpg --import KEYS.asc
makepkg --verifysource -f          # must pass
GNUPGHOME="$(mktemp -d)" makepkg --verifysource -f   # must FAIL: key not known
makepkg --printsrcinfo > .SRCINFO
```

Also try a throwaway unsigned tag in a fork or local mirror and confirm
`makepkg --verifysource` refuses it.

