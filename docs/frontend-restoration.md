# Original frontend restoration

Visual reference and reused team-created PNG assets: [Cha-nu/Justick_front](https://github.com/Cha-nu/Justick_front/tree/f2a2d37b2ba0b5f41f856779318c5d165fc1bc1e). The project owner requested restoration of the team design and reuse of its icons. Original team attribution is retained. Third-party fonts are not copied. No historical API keys, mock prices, or weather credentials were carried over.

- Home: original white/green branding, centered title/search, six original crop illustrations, grade filter, wholesale cards, weather/auction side panels.
- Detail: original /detail/:crop/:grade navigation, three transaction-information cards, blue historical lines, orange forecast points, day/week/month selectors; preserved experiment metrics and provenance.
- Data: real local FastAPI responses. Previous-observation differences, not necessarily yesterday. Unit labels follow original frontend's crop definitions. No live retail or weather data; disabled/unavailable panels are labeled. Auction link opens original external market page; availability not verified.
- The reconstructed service generates only 1/7/28-day point forecasts; do not invent intervening dates or weekly/monthly averages.
- Browser checks verify home cards/assets, search/navigation, grade, price/intake, time filters and responsive layout. New screenshots and actual metrics are uploaded after CI runs.
- Implementation is an adapted React frontend, not a byte-identical copy of the original page code. Original source remains untouched.
