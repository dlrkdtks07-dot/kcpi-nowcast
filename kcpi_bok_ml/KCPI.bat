@echo off
REM ==========================================================================
REM  KCPI.bat - 한국 소비자물가 Nowcast  (2026-10-12)
REM
REM    KCPI.bat            메뉴 (3개)
REM    KCPI.bat run        [1] 실행: 수집 - 품목군 검증 - 공표 리뷰 - 예측 - 대시보드
REM    KCPI.bat dash       [2] 대시보드만 다시
REM    KCPI.bat setup      [3] 최초 설치 / 과거자료 보충, 이어서 [1]
REM
REM  공표 리뷰와 이전 달 예측 성과는 새 CPI 공표월이 있을 때만 자동으로 다시 만든다.
REM  (예전 monthly/review/backfill 은 [1]/[3] 에 합쳤다. 특정 월 리뷰는
REM   python tools\release_review.py --month YYYY-MM --open)
REM  실행 기록: out\logs\kcpi_runs.log (단계별 종료코드)
REM
REM  주의: CP949 + CRLF 로 저장한다. REM 줄에 앰퍼샌드를 쓰지 않는다.
REM ==========================================================================
setlocal EnableDelayedExpansion
chcp 949 > nul
cd /d "%~dp0"
if not exist out\logs mkdir out\logs
set "PYTHONUTF8=1"
set "PY=python"
where py >nul 2>nul && set "PY=py -3"
set "LOG=out\logs\kcpi_runs.log"

set "MODE=%~1"
if not "%MODE%"=="" goto :dispatch

:menu
echo.
echo   ==========================================
echo    KCPI - 한국 소비자물가 Nowcast
echo   ==========================================
echo.
echo    [1] 실행        수집 - 품목군 검증 - 공표 리뷰 - 예측 - 대시보드  (2~3분)
echo    [2] 대시보드만  다시 그리기
echo    [3] 최초 설치   패키지 + 과거자료 전체 수집, 이어서 [1]  (10~20분)
echo    [0] 종료
echo.
set "SEL="
set /p SEL=" 번호 (엔터 = 1): "
if "%SEL%"=="" set "SEL=1"
if "%SEL%"=="1" set "MODE=run"
if "%SEL%"=="2" set "MODE=dash"
if "%SEL%"=="3" set "MODE=setup"
if "%SEL%"=="0" exit /b 0
if "%MODE%"=="" (
  echo   잘못된 입력
  goto :menu
)

:dispatch
if not exist cache\kosis_cpi.csv if /i not "%MODE%"=="dash" set "MODE=setup"
>>"%LOG%" echo %DATE% %TIME:~0,8%  START %MODE%
if /i "%MODE%"=="run"   goto :run
if /i "%MODE%"=="dash"  goto :dash
if /i "%MODE%"=="setup" goto :setup
echo 알 수 없는 모드: %MODE%
echo 사용법: KCPI.bat [run^|dash^|setup]
exit /b 1

REM ================================================================== [1] 실행
:run
echo.
echo [1/5] 데이터 수집 (KOSIS CPI, 오피넷, 금리/환율, 가락, KAMIS)
%PY% tools\fetch_daily.py
set "RC=!errorlevel!"
call :log fetch_daily !RC!
if !RC! GEQ 2 goto :stalecpi
REM 아래 셋은 실패해도 계속 (해당 드라이버만 낡음으로 표시된다)
%PY% tools\fetch_kamis.py
call :log fetch_kamis !errorlevel!
%PY% tools\fetch_garak_items.py --years 1
call :log fetch_garak_items !errorlevel!
REM 월별 외생변수(기상, FRED, ECOS/KOSIS 거시): 묵었을 때만, 하루 1회. 연구용이라 실패해도 계속
%PY% tools\fetch_monthly.py
call :log fetch_monthly !errorlevel!

echo.
echo [2/5] 품목군 검증 (1/2/9/23/30/33 품목군, 457품목, 가중치 990.7)
%PY% cli.py hierarchy --quiet
set "RC=!errorlevel!"
call :log hierarchy !RC!
if !RC! NEQ 0 goto :err

echo.
echo [3/5] 공표 리뷰 (새 공표월이 있을 때만)
%PY% tools\release_review.py --auto --open
call :log release_review !errorlevel!

echo.
echo [4/5] 예측
%PY% cli.py nowcast
set "RC=!errorlevel!"
call :log nowcast !RC!
if !RC! NEQ 0 goto :err

echo.
echo [5/5] 대시보드
goto :dash

REM ================================================================== [2] 대시보드
:dash
%PY% tools\make_dashboard.py --open
set "RC=!errorlevel!"
call :log dashboard !RC!
if !RC! NEQ 0 goto :err
goto :done

REM ================================================================== [3] 최초 설치
:setup
echo.
echo [설치 1/3] 패키지 설치
%PY% -m pip install -r requirements.txt
set "RC=!errorlevel!"
call :log pip !RC!
if !RC! NEQ 0 goto :err

echo.
echo [설치 2/3] 설치 점검 + 자체검증
%PY% check_env.py
if errorlevel 1 goto :err
%PY% cli.py selftest
call :log selftest !errorlevel!

echo.
echo [설치 3/3] 과거자료 전체 수집 (이어받기 가능)
echo        오피넷 과거분은 웹 CSV 로만 받을 수 있다:
echo        오피넷 - 유가정보 - 평균판매가격 - 제품별 - 일간 - 엑셀 저장 후
echo        cache\opinet_hist_YYYY.csv 로 넣고 다시 [3]
%PY% tools\fetch_daily.py --force
set "RC=!errorlevel!"
call :log fetch_daily_force !RC!
if !RC! GEQ 2 goto :stalecpi
%PY% tools\fetch_kamis.py --start 2016-01-01
call :log fetch_kamis_2016 !errorlevel!
%PY% tools\fetch_garak_items.py --years 6
call :log fetch_garak_items_6y !errorlevel!
%PY% tools\kamis_coverage.py
goto :run

REM ================================================================== 보조
:log
>>"%LOG%" echo %DATE% %TIME:~0,8%    %MODE% %1 rc=%2
exit /b 0

:stalecpi
call :log STOP_cpi_stale 2
echo.
echo *** CPI 캐시가 낡았다. 이 상태로 예측하면 안 된다. ***
echo     .env 의 KOSIS_KEY 를 확인하고 아래를 실행할 것:
echo         %PY% tools\fetch_daily.py --force --only cpi
if "%~1"=="" pause
exit /b 2

:err
call :log FAILED 1
echo.
echo *** 실패. 위 메시지를 확인할 것. (실행 기록: %LOG%) ***
if "%~1"=="" pause
exit /b 1

:done
call :log DONE 0
echo.
echo 완료.  결과: out\dashboard.html , out\nowcast_YYYYMM.csv , out\review\index.html
if "%~1"=="" pause
exit /b 0
