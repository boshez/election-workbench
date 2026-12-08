# How to Build a Cultural Index for Election Modelling

Dec 2, 2026 · @Shoaib Taimur

## What a cultural index is

A cultural index turns public attention and mood signals into a daily number per theme, so you can test whether shifts in public mood come before changes in polls or results. It adds to polls and economic fundamentals; it does not replace them.

What it can honestly claim is narrow. Attention is unsigned, because a scandal raises it as much as popularity does. With only a handful of elections, you cannot prove it predicts results. You can test it against poll movements and regional results, and report weak results as weak.

## Step 1: Decide what you are testing against

Start with poll movements as the target, because they give far more data points than elections do. Choose this before touching any data.

| Target | Data points | What it tests | Verdict |
| --- | --- | --- | --- |
| Poll movements over time (Pulse Asia, SWS) | Dozens per cycle | Does attention to a candidate or issue lead poll shifts? | Best first test |
| Regional results by election | Many provinces per election | Do regions with more attention vote differently? | Second test; needs regional signals such as Google Trends region data |
| National result only | One per election | Nothing statistical | Use as illustration only |

Write the question as a testable sentence before you look at results. Example: "A rise in attention to a candidate's page leads that candidate's poll share by 1–4 weeks." List the signals and lags you will test in advance, so you are not fishing through combinations afterwards.

## Step 2: Choose signals and data sources

All the signal sources are free, but each has a catch. The last column says what I checked on 2 December 2026 and what I did not.

| Source | Access | Catch | Checked? |
| --- | --- | --- | --- |
| Wikimedia Pageviews | Free, no key; send a descriptive User-Agent | Attention only (no direction); page renames and bot traffic distort series | Not re-checked today |
| [Google Trends](https://developers.google.com/search/apis/trends) | CSV export; an official API is in alpha with a rolling 5-year window and limited access | Values are scaled 0–100 per request, so overlapping downloads must be stitched | API alpha confirmed from Google's page |
| GDELT DOC 2.0 | Free, no key | Sources disagree on history: some say a rolling 3 months, an older GDELT post says back to 2017. Test with a 2019 query first | Conflicting |
| World Bank, IMF, PSA, SBP | Free | Monthly or quarterly, so lag each value to its release date | Not checked |
| Poll results | Wikipedia opinion-polling pages compile SWS and Pulse Asia polls with sources; SWS holds some datasets at the Roper Center | Pulse Asia offers no bulk download that I found; compile by hand and check each source | Partly checked |

Election results, for the test targets:

| Country | Source | What it has | Checked? |
| --- | --- | --- | --- |
| Philippines | [OpenHalalan](https://data.bettergov.ph/datasets/25) (also on [GitHub](https://github.com/RobertRLeung/OpenHalalan)) | Winners since 2001 and vote counts since 2016. 2013 is reconstructed from a news archive (about 91% of municipalities). 2010 covers national races only. ODbL licence | Confirmed it exists; read the licence terms before reuse |
| Philippines | COMELEC results pages | Official results; IDEA lists them as not machine readable | Confirmed |
| Pakistan | [ECP General Elections Report 2024, Volume II](https://ecp.gov.pk/storage/files/3/General%20Election%20Report%202024%20Vol-II-compressed.pdf) and earlier volumes | Detailed constituency results as PDFs | Confirmed they exist; PDFs need extraction |
| Pakistan | Community datasets on GitHub (for example localpk/PakistanElectionResults, 1970–2018) | Historical results in tables | Found, quality not checked |

A second search on 2 December 2026 found the two sources my first search missed, the Colin Cookman repository and Open Data Pakistan, plus others, listed below. I confirmed that each exists, not how good its data is.

| Country | Source | What it offers | Note |
| --- | --- | --- | --- |
| Pakistan | [Gallup Pakistan Elections Database 1970–2024](https://opendata.com.pk/dataset/pakistan-general-elections-1970-2024) | National Assembly results as CSV, compiled from Election Commission data | Check column definitions |
| Pakistan | [colincookman/pakistan\_elections](https://github.com/colincookman/pakistan_elections) | Candidate and constituency results for major elections over about 25 years, in tidy format | Community source; check the licence |
| Pakistan | [ECP Form-47 provisional results, 2024](https://ecp.gov.pk/general-elections-2024) | Scanned constituency results for the National and provincial assemblies | Scans need extraction. Form 45 and Form 47 figures are disputed, so label which you use and the pull date |
| Pakistan | [Form 47 compilation by the Collective for Social Science Research](https://www.researchcollective.org/publication/compilation-of-election-2024-data-based-on-form-47-published-by-election-commission-of-pakistan-ecp) | 2024 constituency data in Excel and PDF | Snapshot from 12 February 2024, not updated |
| Pakistan | [Kaggle: National Assembly Election 2024](https://www.kaggle.com/datasets/imasadkhursheed/pakistan-national-assembly-election-2024) | Form 47 data in one table | Apache 2.0; third-party |
| Pakistan | [SBP EasyData](https://easydata.sbp.org.pk/apex/f?p=10:10:) | Inflation and other economic series, with an API | Check the API terms |
| Pakistan | Gallup Pakistan and Pulse Consultant polls, via [Wikipedia's 2024 polling page](https://en.wikipedia.org/wiki/Opinion_polling_for_the_2024_Pakistani_general_election) | Voting-intention polls since 2018 | Check each poll's own source |
| Philippines | [UP CIDS Local Government Interactive Dataset](https://elections.cids.up.edu.ph) | Local electoral and fiscal data, 1992–2022 | Stops before 2025 |
| Philippines | [PSA OpenSTAT price indices](https://openstat.psa.gov.ph/Database/Prices/Price-Indices) | CPI for all households and for the bottom 30% | Free; has an API |
| Philippines | [OCTA Research Tugon ng Masa](https://www.philstar.com/headlines/2026/01/24/2503184/wages-emerge-filipinos-top-concern-q4-2025-octa) (via press coverage) | Quarterly national survey of 1,200 adults | Some rounds are commissioned, so note the sponsor |
| Philippines | [Roper Center: Social Weather Stations](https://ropercenter.cornell.edu/social-weather-stations) | SWS survey datasets | Access terms not checked |
| Philippines | [Hugging Face: 2025 elections dataset](https://huggingface.co/gelcloudy/activity/all) | A large 2025 elections dataset | Origin of the numbers not checked |

## Step 2b: Split your sources into a slow layer and a fast layer

Cultural sources come in two layers that you test differently, so keep them apart and never blend them into one score. The fast layer is a time series (attention, media, events) and is tested against poll movements with the lead/lag test in Step 6. The slow layer is regional background (language, religion, ethnicity, values) that barely moves between elections, so it is tested by relating past results by region to it. Checked on 2 December 2026. Figures are as shown on each source's page or search listing, so open the page before quoting a number.

### Philippines

**Slow layer: who people are, by region**

| Source | What it gives you | Catch |
| --- | --- | --- |
| [PSA 2020 Census](https://psa.gov.ph/statistics/population-and-housing/stat-tables) | Releases on ethnicity, religious affiliation, language spoken at home and internet access. The [ethnicity release](https://psa.gov.ph/node/177050) reports 26.0% of the household population as Tagalog, and Bicol as the most homogeneous region. | Statistical tables come as Excel. Mother tongue by area appears only as a [freedom-of-information request](https://foi.gov.ph/requests/census-of-population-2020), so confirm it is a ready download. |
| [World Values Survey, wave 7 (2019)](https://catalog.ihsn.org/catalog/12297) | Values and beliefs. The questionnaire was fielded in Bicol, Cebuano, Filipino, Hiligaynon, Iluko, Tausug and Waray. | The data file has 1,200 valid cases, too few to split by region (my inference). |
| [Asian Barometer](https://www.icpsr.umich.edu/web/ICPSR/studies/23920/versions/V1) | Political values, trust and media use in 18 Asian countries, including the Philippines and Pakistan. The [wave 1 (2002) Philippine record](https://ghdx.healthdata.org/record/philippines-asian-barometer-survey-wave-1-2002) lists ethnicity, languages, religion and mass media. | Microdata is by request, and ICPSR only links out. I have not checked which later Philippine waves exist. |
| [Pew Research](https://www.pewresearch.org/short-reads/2026/06/30/5-facts-about-religion-in-the-philippines/) | National religion figures: 92% Christian, 76% Catholic, 12% Protestant (spring 2026 survey), and 99% believe in God (2024 survey). | National only, not regional. |
| [DHS, NDHS 2022](https://microdata.worldbank.org/catalog/5846) | About 35,000 households, with reliable estimates at national and regional level. Household, wealth and health variables by region. | Data comes from the [DHS Program](https://dhsprogram.com/data/available-datasets.cfm). A health survey, so culture only indirectly. |
| [V-Dem v16](https://v-dem.net/data/the-v-dem-dataset/) | Country-year democracy and civic-space indicators, published March 2026 under CC BY-SA 4.0. | Country-level and annual, so context only. |

**Fast layer: time series**

| Source | What it gives you | Catch |
| --- | --- | --- |
| [DataReportal](https://datareportal.com/reports/digital-2027-philippines) | Media habits. 94.7 million social media user identities in October 2026. | Identities are not unique people. Annual snapshots, not daily data. |
| [Reuters Institute Digital News Report](https://newsinfo.inquirer.net/?p=2249408) | The Philippines is in the [2025 report](https://reutersinstitute.politics.ox.ac.uk/sites/default/files/2025-06/Digital_News-Report_2025.pdf). Trust in news fell from 38% (2025) to 28% (2026) against a global 37%; 42% get news from TV and 10% from print. | Annual. Licensed CC BY 4.0. |
| [ACLED](https://acleddata.com/country/philippines) | Protest and violence events. Coverage includes rido clan violence in the south, the Bangsamoro elections and the drug war. Violence against local officials concentrates in BARMM, especially around elections. | Full event data needs registration. Weekly aggregates are on [HDX](https://data.humdata.org/organization/acled). |
| [PSA Survey on Overseas Filipinos](https://psa.gov.ph/content/2021-overseas-filipino-workers-final-results) | Migration and remittances. OFWs were estimated at 1.83 million in 2021. A [2023 final-results page](https://psa.gov.ph/content/2023-overseas-filipino-workers-final-results) also exists. | Annual, not daily. |
| [Spotify charts via kworb](https://kworb.net/spotify) and [Billboard Philippines Songs](https://www.wikipedia.com/wiki/Philippines_Songs) | Music taste. kworb aggregates daily and weekly Spotify charts for the Philippines. Billboard has compiled a Philippines Songs chart since February 2022. | Spotify's own chart site needs a login. Scraper terms are unchecked. |

### Pakistan

**Slow layer: who people are, by region**

| Source | What it gives you | Catch |
| --- | --- | --- |
| [PBS 2023 Census](https://pbs.gov.pk/result-excel/) | District-level [population, age, religion, language and urbanisation](https://www.dawn.com/news/1846604). The Excel results include tables for religion (Table 9) and mother tongue (Table 11) by province and district. Mother tongue nationally: Punjabi 36.98%, Pushto 18.15%, Sindhi 14.31%, Saraiki 12.00%, Urdu 9.25%, Balochi 3.38% ([PBS summary](https://www.pbs.gov.pk/sites/default/files/population/2023/material/pakistan_census_data.pdf)). | One snapshot per census. |
| [Gallup Pakistan census analysis](https://gallup.com.pk/wp/wp-content/uploads/2024/08/PR-1-Mother-Tongue-Census-2023.pdf) | Compares 2023 mother tongue with the 2017 and 1998 censuses. Punjabi is declining while Pashto, Saraiki and Urdu rise. | A secondary analysis. Take raw numbers from the PBS tables. |
| [World Values Survey, wave 7 (2018)](https://catalog.ihsn.org/catalog/12295/related-materials) | Values and beliefs. The questionnaire was fielded in Urdu. | One country-wide sample, so no regional splits. |
| [Asian Barometer, South Asia](https://ghdx.healthdata.org/print/397693) | The Pakistan wave 2 (2005) record lists languages, religion and mass media. | Old, and access is by request. I have not checked later waves. |
| [Pew Research](https://www.pewresearch.org/search/Pakistan) | Pakistan ranked among the highest for government restrictions on religion and social hostilities, among the 25 most populous countries in 2023. | I found little recent Pakistan opinion data from Pew, so check their catalog. |
| [DHS Pakistan](https://www.dhsprogram.com/data/available-datasets.cfm?ctryid=31) | The 2017-18 survey is nationally representative and [includes Azad Jammu and Kashmir and the former tribal areas](https://ghdx.healthdata.org/print/286783). | 2017-18 is the latest standard DHS I saw listed. |
| [V-Dem v16](https://v-dem.net/data/the-v-dem-dataset/) | Same country-year dataset as above. | Country-level only. |

**Fast layer: time series**

| Source | What it gives you | Catch |
| --- | --- | --- |
| [DataReportal](https://datareportal.com/reports/digital-2027-pakistan) and [NapoleonCat](https://stats.napoleoncat.com/social-media-users-in-pakistan/2026/) | 94.1 million social media user identities in October 2026, 36.1% of the population. NapoleonCat shows about 69 million Facebook users in 2026, about 75% of them men. The gender gap in reach is itself a cultural fact. | Same identity caveat as the Philippines. NapoleonCat is commercial, so check its terms. |
| [Access Now shutdown tracker](https://profit.pakistantoday.com.pk/2025/03/03/pakistan-among-top-countries-imposing-internet-shutdowns-in-2024-report/) | Pakistan recorded 21 internet shutdowns in 2024, its highest annual total. Verified shutdowns are documented in the [STOP dataset](https://www.accessnow.org/campaign/keepiton/). A strong civic-friction signal. | Event counts, not volume. |
| [ACLED](https://acleddata.com/regions/asia-pacific/asia-pacific-countries) | ACLED places Pakistan among the top 20 countries for intensity of political violence. | Same registration rules as the Philippines. |
| [Gallup Pakistan](https://en.wikipedia.org/wiki/Gallup_Pakistan) | Releases one press release every working day on a public-interest issue. The [2021 Almanac of Public Opinion](https://gallup.com.pk/wp/wp-content/uploads/2022/08/Almanac-of-Public-Opinion-Polls-2021.pdf) collects its polls. | A commercial organization. I found reports and press releases, not microdata. |
| [Spotify charts, Pakistan](https://www.soundcharts.com/en/charts/spotify/pakistan) | A weekly Pakistan chart is listed for June 2026. | Spotify launched in Pakistan in February 2021, and [users were still asking for charts in 2022](https://community.spotify.com/t5/Live-Ideas/Community-Connect-Spotify-Charts-in-Pakistan/idc-p/5348094). The history is short, so check when the chart starts. |

### Gaps to know about

- **Pakistan is missing from the Reuters Digital News Report.** The [2025 Asia-Pacific list](https://reutersinstitute.politics.ox.ac.uk/sites/default/files/2025-06/Digital_News-Report_2025.pdf) has no Pakistan entry, so Pakistani news habits need another source.
- **Neither country has a free regional values survey that I found.** The best regional data is census-style (language, religion, ethnicity), not attitudes.
- **Most licences are unchecked.** Confirmed: V-Dem is CC BY-SA 4.0, the [Wikimedia API](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/documentation/access-policy.html) is CC0 and needs a User-Agent header, and the Reuters report is CC BY 4.0.
- **Build a region crosswalk before joining.** The Philippine DHS region list includes BARMM, CAR and MIMAROPA, and the Pakistan DHS covers the former tribal areas. Record boundary dates in the geo table before merging any of this with election results.

## Step 3: Collect and align the data

Put every signal on one daily grid in one tidy table, and never edit the raw files.

1. Fix the list of items first: 10–20 pages or topics per theme, in each language, with page titles copied exactly. Save the list in a config file.
2. Pull each series into a raw file and log the pull date. Never edit raw files; all cleaning happens in code.
3. Pick one time zone and one date key for everything.
4. Mark low-frequency series (such as long-range Google Trends, which comes weekly) as weekly. Interpolating them to daily smooths the data and can create fake leads, so do it only on purpose.
5. Date macro series by their release date, not the period they describe.
6. Store one tidy table with the columns: date, signal, value, source, pulled\_at.

## Step 4: Clean it without looking ahead

Every cleaning step may use only data from before the day it is applied to. Anything that uses the whole series leaks the future into the past and makes weak signals look strong.

1. Remove the weekday pattern, using only past weeks.
2. Cap extreme values at 4 standard deviations, using the trailing standard deviation.
3. Convert to a trailing z-score, which says how unusual today is compared with the recent past:

```latex
z_t = \frac{x_t - \operatorname{mean}(x_{t-W:t-1})}{\operatorname{std}(x_{t-W:t-1})}
```

Choose the window W (for example 90 days) before testing. If you try several windows, count each as a comparison in Step 6.

Never detrend or standardize with the full-sample mean. Fit anything of that kind only on the training period. Then write a unit test that changes tomorrow's value and checks that today's z-score does not move.

## Step 5: Build sub-indices and weights

Keep four separate sub-indices and do not merge them into one number until each has been tested.

| Sub-index | What it captures | Example inputs | Has direction? |
| --- | --- | --- | --- |
| Attention | How much people are looking at the election | Pageviews and searches for candidates and election topics | No |
| Economic stress | Material strain | Inflation and price series; news volume on prices and fuel | Yes, higher means worse |
| Civic friction | Distrust of institutions | News tone about government and corruption | Yes, higher means worse |
| Escapism (control) | General interest in entertainment and sport | Pageviews of entertainment and sports pages | No |

Within each sub-index, average the z-scores with inverse-volatility weights, so one noisy topic cannot dominate: each item's weight is proportional to 1 divided by its trailing standard deviation. Track both the level and the 7-day change.

Optionally subtract the escapism control from attention, to remove shifts in overall internet traffic.

## Step 6: Validate before believing it

A lead that does not survive steps 3 to 5 below is a mirage. Treat it as noise.

1. Remove shared trends first, by detrending (fitted on the training period only) or differencing, so two rising series do not look related.
2. Check lead and lag correlation across a window such as −30 to +30 days (or weeks, for polls).
3. Test significance with a block permutation test. Shuffle the series in blocks at least as long as its memory (14 days is a starting point), and compare against the strongest correlation found across all lags, so the p-value reflects how many lags you looked at.
4. Correct across signals with Holm or a false discovery rate, because you are testing many.
5. Walk forward: tune on the early period, freeze every choice, then test once on the later period.
6. Report the size of the effect and a range, not only p-values, and report null results.
7. Sanity check the pipeline: plant a known fake lead in synthetic data and confirm it is found, and confirm that a randomly shifted series scores near zero.

## Pitfalls and build checklist

The most common failures are leaks from the future and too many comparisons on too little data.

- **Attention has no direction.** Scandals and popularity look the same.
- **Look-ahead.** Full-sample means, detrending or interpolation quietly leak the future.
- **Page renames and bots.** Pin the page list and use user traffic only.
- **Google Trends scaling.** Each download is scaled on its own, so stitch overlaps carefully.
- **Few elections.** Do not claim prediction; claim what the tests show.
- **Who is online.** English Wikipedia and web searches over-represent urban, connected users, so say which population the index describes.

Build checklist:

- [ ] Write the testable question, signals and lags before looking at results
- [ ] Fix the item list and save it in a config file
- [ ] Pull Wikipedia pageviews for at least 10 pages and log the pull date
- [ ] Download and stitch Google Trends CSVs for the Philippines
- [ ] Build the daily grid and the tidy table
- [ ] Implement the trailing z-score and unit-test that it cannot see the future
- [ ] Build the four sub-indices with inverse-volatility weights
- [ ] Run lead and lag checks against poll movements
- [ ] Run the block permutation test on the maximum correlation, with a correction across signals
- [ ] Run one walk-forward test and write up the result, including nulls
