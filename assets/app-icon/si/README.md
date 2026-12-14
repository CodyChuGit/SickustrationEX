# SickustrationEX app icon: the "Si" tile

SickustrationEX shows its own "Si" tile instead of VectorCraft's engraved dragon, the same way
ShotoPhopEX shows its "Sp" tile. The dragon files one folder up stay as upstream left them; the
code points here instead (`crates/ui-egui/src/brand.rs`, `crates/ui-egui/src/lib.rs`,
`apps/vectorcraft/src/main.rs`, `apps/vectorcraft/src/build_channel.rs`, `apps/vectorcraft/build.rs`
and `xtask/src/bundle.rs`). The tile is a rounded square with two letters; it is not Adobe's
artwork and the repository carries no Adobe mark.

## Palette

| Colour | Hex | Used for |
|---|---|---|
| Dark brown | `#330000` | the rounded tile |
| Orange | `#FF9A00` | the "Si" |

## Geometry

A full-bleed rounded square (`viewBox="0 0 512 512"`, corner radius 112, as the dragon tile), "Si"
in Inter Display Bold at 56% of the tile, centred. The macOS file adds Apple's transparent margin.

## Files

| File | Used by |
|---|---|
| `si.svg` | the master (text-based) |
| `si-128.png` | `brand.rs` and `lib.rs`: the app-bar mark and About box |
| `si-256.png` | `main.rs`: the window and taskbar icon on Windows and Linux; also `docs/images/si-logo.png` for the README |
| `si-macos-512.png` | `main.rs`: the Dock icon on macOS |
| `si-1024.png` | docs and listings |
| `si.ico` | `build.rs`: the Windows `.exe` resource icon (PNG entries at 16 to 256 px) |
| `si.icns` | `cargo xtask bundle`: the macOS app bundle icon |

## Regenerating

Rendered by ShotoPhopEX's `packaging/icon-tile.py` (github.com/CodyChuGit/ShotoPhopEX):

```sh
python3 -I icon-tile.py <out-root> si Si "#330000" "#FF9A00"
```

then copy `si.svg`, `si-1024.png`, `si-macos-512.png`, `si.ico`, `si.icns` and the 128 and 256
px `hicolor` PNGs here under the names above.

Licence: MIT OR Apache-2.0, as `../LICENSE.txt`.
