# CPI 예측 작업 폴더

```
CPI/
  kcpi_bok_ml/      ★ 운영 모형. 여기만 보면 된다 (KCPI.bat, README.md, CLAUDE.md)
  docs/             원논문(BOK 이슈노트 2024-25 PDF) · 모형점검비교 보고서(2026-09-15)
  _archive/         압축 보관 — 열어볼 일 없음
    kcpi_versions_20260902.tar.gz         v2·v3·v4 구버전, 흡수 전 폴더
    backups_20260915-20261008.tar.gz      개선 작업 전 백업 전부(_backup_*),
                                          infomax 폴더의 옛 zip·루트 사본
```

병행 시스템: `C:\Users\infomax\files\kcpi_nowcast` (infomax 원본, 작업 스케줄러
"KCPI Nowcast Daily" 가 매일 10:00 실행). 그쪽 성질별 라우팅을 2026-09-15 에
`kcpi_bok_ml/bokml/routed/` 로 이식했고, 이후 개선은 이 폴더에만 들어갔다.
