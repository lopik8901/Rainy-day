# What a 0 to 15 minute rain nowcast should look like for air traffic controllers

Literature check, 10 December 2026. Scope: terminal-area convective weather products, what a
15-minute lead time can support, thresholds, aviation-style verification, Changi specifics and
human factors.

How to read this file:

- **[opened]** means I opened the source and read the passage myself (web page, or the PDF text).
- **[snippet]** means I only saw a search-engine summary. The source itself refused the fetch or I did not open it. Treat these as leads, not facts.
- Section 7 lists everything I could not confirm.

Short names used below: LL = MIT Lincoln Laboratory, HKO = Hong Kong Observatory,
MSS = Meteorological Service Singapore, AIP = Singapore Aeronautical Information Publication.

---

## 1. Products that terminal controllers and supervisors actually use

### ITWS (FAA Integrated Terminal Weather System, built by LL)

- Shows the leading edge of level 3 weather as a solid line and the "storm extrapolated positions at 10 and 20 minutes" as dashed lines, plus storm motion. [opened] https://archive.ll.mit.edu/mission/aviation/publications/publication-files/atc-reports/Allan_2005_ATC-320_WW-13783.pdf
- The TRACON precipitation product and the storm motion / extrapolated position computed from it update every 30 seconds. [opened] (same report, section 1 and Table 1)
- Alert boxes change colour when a hazard is detected; the lightning box turns yellow when lightning is within 20 nmi of the airport. [opened] (same report)
- Users of the 10 and 20 minute product asked for more: the full extent of the weather, growth and decay, forecasts to 60 minutes, animated loops, and when the weather would *stop* affecting operations. The accuracy they needed in time and space went up as the airspace got closer to the runways. [opened] https://archive.ll.mit.edu/mission/aviation/publications/publication-files/ms-papers/Hallowell_1999_ARAM_MS-13098_WW-18698.pdf
- The resulting Terminal Convective Weather Forecast offered loops and fixed images at 10, 20, 30, 40, 50 and 60 minutes. Solid yellow marked a high probability of level 3+ weather and hatched yellow a moderate probability. Real-time accuracy scores sat beside the forecast. [opened] (same Hallowell paper)
- Decisions with the highest measured benefit, in order: anticipating the closing and reopening of arrival and departure fixes; anticipating impacts on runways and runway configuration; optimising traffic patterns inside the TRACON. Also listed: recognising that a runway will stay open as storms pass, and positioning holding aircraft for quicker landings. [opened] (Allan 2005, link above)

### CIWS and CoSPA (FAA en route and strategic, built by LL and partners)

- CIWS: 1 km resolution, five-minute updates, zero-to-two-hour forecast loops. [opened] https://archive.ll.mit.edu/publications/journal/pdf/vol16_no1/16_1_3Wolfson.pdf
- The CIWS forecast uses a colour scheme that "cannot accidentally be mistaken for current weather", and shows 30, 60 and 120 minute contours over current weather so users can check past forecasts against truth. [opened] (same article)
- Accuracy scores are shown on the forecast display so the user can judge how much to trust each lead time. [opened] https://archive.ll.mit.edu/publications/journal/pdf/vol16_no1/16_1_4EvansDucot.pdf
- An accurate picture of the *current* weather was found to be at least as important as the forecast. [opened] (same Evans and Ducot article)
- CoSPA began in 2008 as 2 to 6 hour forecasts joined to the CIWS 0 to 2 hour forecast, for strategic planners; users asked for 8 hours. Extrapolation does well at 0 to 2 hours and models do better past 3 to 4 hours. [opened] https://archive.ll.mit.edu/mission/aviation/publications/publication-files/ms-papers/Dupree_2009_ARAM_MS-37082_WW-16580.pdf

### RAPT (Route Availability Planning Tool, New York departures, LL)

- One row per departure route, one column per future departure time in 5-minute steps out to 30 minutes. Cells are red (blocked), yellow (partial or uncertain), dark green (insignificant weather) or green (clear), with a note on where along the route the blockage is. It supports closing and reopening departure routes. [opened] https://archive.ll.mit.edu/publications/technotes/RAPT.html
- This is the closest published model for "route or sector status by time" from a short nowcast, and its horizon (30 minutes) is close to ours.

### HKO aviation thunderstorm nowcast (ATNS) and airport lightning alerts (ATLAS)

- ATNS forecasts radar echoes up to 1 hour ahead in 6-minute steps, refreshed every 6 minutes. The display is split by runway configuration (07ARR, 07DEP, 25ARR, 25DEP), each showing only the relevant routes and waypoints, and it highlights when a significant part of the airspace is or will be affected. It is for tactical ATC decisions. [opened] https://www.hko.gov.hk/en/aviat/outreach/35th/atns.htm
- The original prototype overlaid arrival and departure routes on the forecast, used red for severe, yellow for moderate and green for light, and added a table giving a time series of predicted impact at chosen waypoints. [opened] https://www.hko.gov.hk/en/publica/reprint/files/r797.pdf
- ATLAS issues a RED alert when cloud-to-ground lightning is within 1 km of the airport boundary and AMBER within 5 km of the airport centre, observed or predicted. It predicts 12 minutes or shorter ahead, by moving lightning clusters along radar-derived motion vectors, and updates every minute. [opened] https://ams.confex.com/ams/pdfpapers/130793.pdf
- On AMBER, non-essential ramp work stops; on RED, all outdoor apron work stops (refuelling, baggage, boarding by steps). [opened] https://www.hko.gov.hk/en/aviat/outreach/observation/26th/atlas.htm

### Singapore (MSS and CAAS)

- The AIP lists, for ATS use: aerodrome warnings, wind shear warnings, SIGMET, and rain intensity radar plots at 70, 240 and 480 km on the Aviation Weather Services Portal. It does not mention any nowcast product. [opened] https://aim-sg.caas.gov.sg/aim-content/uploads/aip/2025-07-24/final/2025-06-12-Non-AIRAC/html/eAIP/GEN-3.5-en-GB.html
- [snippet] MSS and CAAS run a "Weather Window": a colour-coded categorical thunderstorm forecast table for watch areas (en route sectors, approach, waypoints, holding areas, aerodromes), valid 24 hours and updated every 3 hours, plus shift-start briefings. MSS also has a radar and model blend giving nowcasts out to about 3 hours. This is a planning product, not a minute-scale one. Source refused the fetch (HTTP 403). https://www.icao.int/sites/default/files/APAC/Documents/edocs/APPENDIX-1-SIN.pdf
- CAAS and NEA announced a National Aviation Meteorological Programme on 9 December 2025. It includes better lightning nowcasting and a zone-based lightning risk assessment to replace the single fixed radius now used at Changi. [opened] https://www.nea.gov.sg/media/news/news/index/spore-to-tackle-effects-of-weather-on-aviation

### Europe (SESAR)

- The one SESAR item I could open is 4DSkyways (PJ.18W2 Solution 53): thunderstorm polygons ("adverse weather areas") fed into controllers' conflict detection tools. It says nowcast systems can predict storm movement "at least up to 15-30 minutes" ahead. Controllers in the April 2022 exercise found it feasible and acceptable. It is en route oriented, not terminal. [opened] https://sesarju.eu/node/4138
- I found no EUROCONTROL or SESAR tool aimed at approach controllers with a 0 to 15 minute product. See section 7.

---

## 2. What 15 minutes can and cannot support

Honest summary: 15 minutes is a tactical and ground-operations horizon. It does not support
flow management. The sources agree on this.

**Supported at 0 to 15 minutes**

- Airport lightning stops. HKO runs exactly this at 12 minutes or shorter. [opened] https://ams.confex.com/ams/pdfpapers/130793.pdf
- "Will the runway or final approach be hit, and when will it clear?" ITWS users were given 10 and 20 minute storm positions for this, and recognising that one runway would remain open carried the largest per-decision weight in the LL benefits model (from Memphis feedback). [opened] https://archive.ll.mit.edu/mission/aviation/publications/publication-files/atc-reports/Allan_2005_ATC-320_WW-13783.pdf
- Releasing held aircraft so they land as soon as the storm leaves. In the LL example a 20-minute runway blockage costs far less delay if arrivals are released early, because held aircraft need flying time to reach the runway. [opened] (same report, section 2.2.2)
- Reopening routes promptly. RAPT's largest gain came from supporting the "easy" decision of reopening a route once the weather had passed: savings went from about 2,600 to 5,600 delay-hours a year after a timer showing how long a route had been clear was added, with training. [opened] https://archive.ll.mit.edu/mission/aviation/publications/publication-files/ms-papers/Reynolds-H_2010_HFES_MS-46639_WW-26438.pdf
- Vectoring and choice of arrival or departure fix inside the terminal area. HKO found its product "reliable up to 12 minute ahead" within 50 km of the airport, and good to 60 minutes only within 15 km in one case. [opened] https://www.hko.gov.hk/en/publica/reprint/files/r797.pdf
- Wind shear advisories are already short-fused: at Changi ATC passes a warning for the next half hour once shear of 15 kt or more is observed or reported. [opened] (AIP GEN 3.5, above)

**Not supported at 15 minutes**

- Go-arounds on short final cannot be predicted from weather data. LL found it "impossible to use weather data to predict pilot behavior in the final 10-15 miles"; nearly all pilots stay on course until one deviates. [opened] https://archive.ll.mit.edu/mission/aviation/publications/publication-files/ms-papers/Rhoda_2002_ARAM_MS-15308_WW-16138.pdf
- Rerouting to another corner post, en route holding and diversion are usually decided "many miles outside of the terminal", so they need more than 15 minutes. Rerouting to another corner post was almost half of all avoidance decisions; holding was 60% when weather sat over the airport. [opened] https://studio.m-anage.com/ams/91Annual/webprogram/Manuscript/Paper187071/Matthews-DeLaura_Terminal_CWAM-mpm_for%20review.pdf
- Flow measures. One 18-minute halt to arrivals at Hong Kong led to about 3 hours of holding. Avoiding that needs hours of notice, which is why HKO and the FAA built 2 to 12 hour products. [opened] https://www.hko.gov.hk/en/publica/reprint/files/r797.pdf and https://www.hko.gov.hk/en/publica/reprint/files/r1020.pdf
- Runway configuration changes: listed as an ITWS benefit, but ITWS users asked for 60 minutes for planning. I found no source stating the minimum notice for a runway change. Not confirmed.

---

## 3. Thresholds that matter

**Radar intensity**

- FAA controller terms: light under 30 dBZ, moderate 30 to 40, heavy over 40 to 50, extreme over 50. En route centres do not display anything under 30 dBZ. [opened] https://www.faasafety.gov/files/gslac/library/documents/2006/Oct/6581/Revised%20ATC%20Terms%20for%20Weather%20Radar%20Echoes.pdf
- Old six-level scale: level 2 = 30 dBZ, level 3 = 41 dBZ, level 4 = 46, level 5 = 50, level 6 = 57. The LL terminal forecast was a forecast of "level 3+", that is 41 dBZ and up. [opened] (Hallowell 1999, link in section 1)
- In terminal airspace pilots "generally avoided VIP level 3 weather with an echo top height greater than 35 kft". Level 2 with tops above 40 kft sometimes mattered too, and pilots flew through heavier rain when tops were low. Intensity is the main predictor, height the second. [opened] (Matthews and DeLaura, link in section 2)
- **Mapping to our classes: not confirmed.** I could not find the dBZ or mm/h boundaries of NEA's "moderate" and "heavy" image classes. The data.gov.sg page says the colour mapping is in a separate API specification file, which I did not read. [opened] https://data.gov.sg/datasets/d_418e9ac3414fd927b7405631e0a7bc82/view Working assumption only: "heavy" plays the role of level 3+ (41 dBZ and up) and "moderate" the role of 30 to 40 dBZ. This must be checked with MSS before any claim is made.
- We have no echo tops. The literature says intensity alone over-warns for low-topped rain.

**Lightning distance**

- Changi: lightning risk notifications use a 6 km radius. [opened] (NEA release, section 1)
- Hong Kong: 1 km (red) and 5 km (amber). [opened] https://ams.confex.com/ams/pdfpapers/130793.pdf
- United States: no standard. Common practice is within 5 miles, resuming 10 or 15 minutes after the last strike; procedures differ by airport and airline. [opened] https://studio.m-anage.com/ams/95Annual/webprogram/Handout/Paper265940/AMS%20Lightning%20Procedures%20Survey.pdf
- We forecast rain, not lightning. Any lightning use needs a lightning data source; radar "heavy" cells near the ring are only a proxy.

**Wind shear and aerodrome warnings at Changi**

- Strong wind shear is 15 to 30 kt, severe is over 30 kt. Aerodrome warnings are issued for thunderstorm, squall, gusts of 35 kt or more, visibility 800 m or less. There is no heavy rain criterion. [opened] (AIP GEN 3.5, link in section 1)
- Low visibility procedures are not used during thunderstorms, and simultaneous parallel approaches are suspended in adverse weather. [opened] https://aim-sg.caas.gov.sg/aim-content/uploads/aip/2025-07-24/final/2019-06-20-Non-AIRAC/html/eAIP/AD-2.WSSS-en-GB.html

**Runway contamination**

- The runway condition code is set by water *depth*: wet up to 3 mm (code 5), more than 3 mm standing water (code 2). It is assessed by airport staff per runway third. [opened] https://www.caa.co.uk/commercial-industry/airports/safety/runways/new-contaminated-runway-reporting-system/
- I found no authoritative rain-rate threshold that maps to 3 mm of standing water. Not confirmed; do not claim a runway-contamination product.

---

## 4. How such products are verified for aviation

- **Route status against truth.** RAPT forecast status (green, yellow, red) is compared with the status computed afterwards from actual weather, as a 3 by 3 table. In summer 2009, 87% of forecasts matched exactly and 0.33% were two levels out; a forecast red was truly red 71% of the time. A fast proxy score did poorly and was dropped. [opened] https://archive.ll.mit.edu/mission/aviation/publications/publication-files/ms-papers/Hayward_2010_ARAM_MS-42560_WW-26438-poster.pdf
- **Waypoint time series.** HKO checks forecast against actual impact at each waypoint and along each arrival and departure path, and reports results by distance from the airport and lead time. [opened] https://www.hko.gov.hk/en/publica/reprint/files/r797.pdf
- **Event POD and FAR plus time in alert.** ATLAS red alerts: POD 91%, FAR 61%, and red alert in force for 0.20% of all minutes (Jul 2005 to Aug 2006). The "alert duration percentage" is the cost side: how much ramp time is lost. [opened] https://ams.confex.com/ams/pdfpapers/130793.pdf
- **Operational outcome.** RAPT was judged on delay-hours saved and on "time to first departure" after a route cleared, not on forecast scores. Excessive flip-flopping of status was the main barrier to use in 2007 and had to be damped. [opened] (Reynolds 2010, link in section 2)
- **Real-time score on the display.** The LL forecasts score their own recent 30, 60 and 120 minute forecasts and show the number to the user. [opened] (Wolfson and Clark, section 1)
- **Grid scores are still used offline,** with a neighbourhood. One LL case: CSI 84 at 10 minutes falling to 46 at 60 minutes for a line storm; airmass storms score far lower. [opened] https://archive.ll.mit.edu/mission/aviation/publications/publication-files/ms-papers/Wolfson_1999_ARAM_MS-13335_WW-10100.pdf
- [snippet] NOAA work verifies convective forecasts on air traffic sectors by comparing how much of each sector is passable in forecast and in truth. Not opened. https://ams.confex.com/ams/14Meso15ARAM/webprogram/Manuscript/Paper191121/lacketal_2011_aram14.1_final.pdf

---

## 5. Changi and the Singapore FIR

- Aerodrome reference point 01°21'33.16"N 103°59'21.57"E (the control tower). Runways 02L/20R and 02C/20C lie on 023° / 203° true and are 4,000 m long. [opened] (AIP AD 2 WSSS, section 3)
- A third runway, 02R/20L, appears in current procedures. [opened] https://aim-sg.caas.gov.sg/aim-content/uploads/aip/2025-07-24/final/2024-03-21/html/eAIP/ENR-1.5-en-GB.html
- Holding areas by runway direction: SAMKO for runway 02 arrivals, NYLON for runway 20 arrivals, HOSBA as an intermediate hold. Arrival routes are specific to runway direction and aircraft are vectored to the approach before the last waypoint. [opened] (ENR 1.5, above)
- I did not get coordinates for SAMKO, NYLON or HOSBA, or the arrival and departure fixes. They are in AIP ENR 4.4 and the WSSS AD 2.24 charts. Whether they fall inside our 70 km grid is not confirmed.
- Changi wind shear sensing: 15 surface wind sensors, X, C and S band radars and two wind lidars; shear detection within 20 km, storm monitoring to 480 km. [opened] (AIP GEN 3.5)
- Thunderstorm days at Changi (1991 to 2020 means): fewest in February (5) and January (6), most in April (20) and November (19). Storms are mostly afternoon and early evening. Inter-monsoon winds are light and variable; northeast monsoon winds are northerly to northeasterly; southwest monsoon winds are southeasterly to southerly. [opened] https://www.weather.gov.sg/climate-climate-of-singapore/
- Lightning is recorded at the Changi climate station on nearly one day in two. [opened] (NEA release, section 1)
- Sumatra squalls are organised lines moving eastward from Sumatra or the Malacca Strait, mostly in the southwest monsoon, with gusts of 40 to 80 km/h between predawn and midday. [opened] https://www.weather.gov.sg/climate-climate-of-singapore/
- A 33-year study finds squalls more frequent April to November, landfall mainly in the morning, lasting about 2 hours. Abstract only. [opened, abstract] https://sciety.org/articles/activity/10.1007/s00382-025-07766-w
- So there are two regimes: fast, organised, eastward squall lines (extrapolation should do well) and slow, short-lived afternoon cells in light winds (hard for any extrapolation). The second half of that sentence is my inference, not a sourced statement. I found no published storm speed or direction statistics for Singapore.
- Published Singapore nowcasting: an MSS-led deep-learning model trained on 5-minute C and S band composite rain rates, rolled forward to 90 minutes. The authors note that extrapolation and pre-trained models "struggle to beat a persistence forecast" at 30 to 60 minutes, and that storm initiation is poorly captured. This matches our result. [opened, abstract] https://studio.m-anage.com/ams/40RADAR/webprogram/Paper426290.html

---

## 6. Presenting uncertain forecasts to controllers

- LL chose a deterministic forecast because it "requires the least amount of user interpretation", and showed uncertainty through a real-time accuracy score instead. [opened] https://archive.ll.mit.edu/publications/journal/pdf/vol16_no1/16_1_3Wolfson.pdf
- When LL did show probabilities (San Francisco stratus clearing), the 90% figures verified reliably, yet traffic managers "remained reluctant" to act on a probability-based rule. [opened] (same article)
- Where probability was shown to terminal users it was two levels only (high, moderate), and users said two levels were enough. [opened] (Hallowell 1999, section 1)
- Categories with traffic-light colours are the norm: RAPT red, yellow, green; HKO red, yellow, green and red, amber alerts. [opened] (RAPT technote and HKO r797, section 1)
- Forecast must not look like current weather. [opened] (Wolfson and Clark, section 1)
- Stability matters more than sharpness: status that flips between updates stopped managers using RAPT until it was damped. [opened] (Reynolds 2010, section 2)
- Trust came from getting the operational model right and from being in the room; a usable screen "does not ensure adequate decision support". [opened] (Reynolds 2010)
- False-alarm tolerance depends on the cost of a miss. For lightning, a FAR of 61% is in operational use alongside a POD of 91%. [opened] https://ams.confex.com/ams/pdfpapers/130793.pdf
- [snippet] For en route conflict alerts, 45% of alerts were false and controllers showed no "cry wolf" slowing of response (Wickens and others, Human Factors, 2009). Not opened. https://portfolio.erau.edu/en/publications/false-alerts-in-air-traffic-control-conflict-alerting-system-is-t/
- FAA limits controller weather to four intensity terms because more levels add clutter. [opened] (FAA radar terms document, section 3)
- I found no study that measured controllers (rather than pilots or the public) using probabilistic weather displays. Not confirmed either way.

---

## 7. Could not confirm

- All ICAO APAC papers on Singapore's Weather Window and MET-ATM work: HTTP 403. Details in section 1 are from search summaries only.
- MITRE's article on its CAAS thunderstorm project (said to call current practice "largely reactive"): HTTP 403. https://www.mitre.org/news-insights/impact-story/when-thunderstorms-impact-flights-finding-right-sized-solution
- FAA Order 7110.65 weather section, FAA ITWS page, ACRP Report 8 on lightning warning, LL CIWS product description (ATC-317), RAPT 2007 usage report (ATC-339): all HTTP 403. The FAA dBZ terms and the lightning practice above come from other documents that I did open.
- HKO ATNS amber and red thresholds in dBZ: the page says they exist but gives no numbers.
- NEA image class boundaries in dBZ or mm/h. Not found.
- Lo and Orton (2016) squall climatology and the 2025 Climate Dynamics full text: paywalled. A figure of roughly 60 squalls a year appears in a secondary source only.
- Sumatra squall speed; typical afternoon storm motion over Singapore: not found.
- Any rain-rate figure for runway standing water: not found.
- Notice needed for a runway direction change at Changi: not found.
- Any EUROCONTROL or SESAR terminal product at 0 to 15 minutes: not found.
- HKO final report on Singapore in the aviation research demonstration project: certificate error. https://avrdp.hko.gov.hk/doc/SSC-Concluding-Meeting/FInal_report_SIN.pdf

---

## Recommendations for this prototype

1. **Sell it as an "impact and all-clear" tool for the aerodrome and final approach, not as a flow tool.** State plainly that 15 minutes does not support rerouting, holding plans or diversions. Source: terminal avoidance decisions are made many miles out (Matthews and DeLaura); 18 minutes of halted arrivals cost 3 hours of holding (HKO r797).
2. **Replace the map-first view with a status table: rows are warning areas, columns are now, +5, +10, +15 minutes, cells are green, yellow or red.** Keep the map as a second panel with routes overlaid. Source: RAPT timeline; HKO waypoint table.
3. **Warning areas (first cut, to be agreed with ATCOs):** (a) a 6 km circle on the aerodrome reference point, matching Changi's lightning radius; (b) one final-approach box per runway direction, about 20 to 35 km out along 023° / 203° true, which HKO equates to 4 to 7 minutes before touchdown; (c) the matching departure boxes; (d) SAMKO, NYLON and HOSBA holds if they fall inside the grid. Show only the boxes for the runway direction in use, as HKO does. Sources: NEA release; AIP AD 2 and ENR 1.5; HKO r797 and ATNS page.
4. **Thresholds: red when the "heavy" class is forecast in the area, yellow for "moderate".** Label them as stand-ins for FAA heavy (over 40 dBZ, old level 3+) and moderate (30 to 40 dBZ) until MSS confirms the class boundaries. Say that no echo-top information is used. Sources: FAA radar terms; Hallowell 1999; Matthews and DeLaura.
5. **Add a time-to-impact and a time-to-clear readout per area, and a "clear for N minutes" timer.** The all-clear side is where RAPT and ITWS found most of the benefit and it is the easier forecast. Sources: Reynolds 2010; Allan 2005; Hallowell 1999 user needs.
6. **Keep it deterministic with at most two confidence levels, damp status changes between 5-minute updates, and draw forecast in a style that cannot be read as current radar.** Show a rolling "last hour hit rate" per lead time on screen. Sources: Wolfson and Clark; Hallowell 1999; Reynolds 2010 on volatility; Evans and Ducot.
7. **Verify by area and event, and keep cell-by-cell CSI for the appendix.** Report: (a) the 3 by 3 table of forecast against true status per area and lead time, with exact-match and two-level-error rates (RAPT got 87% and 0.33%); (b) event POD and FAR for "red in the aerodrome circle within 15 minutes"; (c) lead time gained over simply watching the current radar; (d) percentage of time in red, the cost of over-warning (ATLAS: 0.20%); (e) error in minutes of the predicted clear time. Compare each against persistence and extrapolation. Sources: Hayward 2010; Li and Lau (ATLAS); HKO r797.
8. **Split every result into squall-line days and afternoon airmass days.** Skill will differ sharply, and controllers should be told which regime the tool is in. Sources: Wolfson 1999 (line storm against airmass scores); MSS climate page; Becker and others 2023.
