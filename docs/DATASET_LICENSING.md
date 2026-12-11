# OPM-MEG Dataset Licensing

Licences as stated by each source, verified 2026-12-11. "unknown" means no
licence text was found — do not assume permissive terms.

| Dataset | Licence | Basis | Caveats |
|---|---|---|---|
| `ucl_opm_auditory` | **unknown** | OSF file `tp324`; OSF node `rxvq7` ("MNE") has `license: null`; MNE docs page states no terms | Distributed through the MNE dataset registry for tutorials. Research use is implied by the tutorial context but **no explicit grant found**. Resolve with UCL/Maguire group before redistribution or commercial use. |
| `ose_nictitaku209` | CC BY 4.0 | Terms-of-use page on vbmeg.atr.jp | Requires attribution message: "This data was obtained from the OSE dataset (https://vbmeg.atr.jp/nictitaku209/)". Scientific/educational purposes per page. |
| `mendeley_p3dfxmky46` | CC BY 4.0 | Mendeley dataset page (v4) | Standard CC BY attribution to Spedden et al. / UCL. |
| `zenodo_8161058` | CC BY 4.0 | Zenodo record metadata | Attribution to O'Neill et al.; paper is CC BY too. |
| `zenodo_11126593` | CC BY 4.0 | Zenodo record metadata + eLife paper (CC BY) | Attribution to Rier et al.; contains children's data — handle per institutional policy even though licence permits research use. |

## Rules for this project

1. **Never commit downloaded data** to the repository; `datasets/data/` is
   a local cache (gitignored).
2. Attribution strings above must appear in any derived release/model card.
3. The released Meta weights are CC BY-NC — combining them with these
   datasets for a released model needs a separate licence review.
4. `ucl_opm_auditory` stays flagged `licence: unknown` in the registry
   until clarified; prefer the CC-BY datasets for anything shipped.
