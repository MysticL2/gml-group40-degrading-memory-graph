# Rules for fewer, stronger term links: Caroline (conv-26)

Made by `python src/term_options.py Caroline`. Numbers only. Nothing here changes the graph.

"Any shared term" links two memories as soon as they share one kept term (`src/config.py`: X = 10%, cap 12). It made the graph too dense, and many links through one ordinary word were weak. Each rule below starts from it.

- **1**: each memory keeps its 3 strongest term links. A link stays if it is in the top 3 of either memory. Equal weights are ordered by topic similarity.
- **2**: a concept may appear in at most 5% of the memories.
- **3**: the two memories share 2 or more terms, or a named entity.
- **4**: drop the 19 nouns that at least 10 of the 20 speakers use in 2 or more memories: class, dream, experience, family, friend, game, impact, importance, joy, life, love, memory, nature, passion, peace, project, support, trip, work.
- **5**: rule 3, and one shared concept is also enough when the topic similarity of the two memories is at least 0.4. **This is the rule the graph uses.**

"With a name" counts links of kind entity or both. "New pairs" are term links between two memories that have no topic link and no conversation link. "All links in the graph" adds the conversation and topic links, which no rule changes.

## Caroline

| rule | term links | with a name | words only | new pairs | all links in the graph | links per memory | memories with no term link | most links on one memory |
|---|---|---|---|---|---|---|---|---|
| Any shared term | 412 | 1 | 411 | 303 | 531 | 10.4 | 10 (10%) | 24 |
| 1: top 3 per memory | 167 | 1 | 166 | 90 | 318 | 6.2 | 10 (10%) | 15 |
| 2: X = 5% | 159 | 1 | 158 | 100 | 328 | 6.4 | 18 (18%) | 13 |
| 3: 2+ terms, or a name | 66 | 1 | 65 | 25 | 253 | 5.0 | 49 (48%) | 13 |
| 4: no generic words | 346 | 1 | 345 | 248 | 476 | 9.3 | 16 (16%) | 22 |
| 5: rule 3, or one word and similarity 0.4+ (in the graph) | 270 | 1 | 269 | 163 | 391 | 7.7 | 15 (15%) | 20 |

## All 20 speakers

| rule | term links | with a name | words only | new pairs | all links in the graph | links per memory | memories with no term link | most links on one memory |
|---|---|---|---|---|---|---|---|---|
| Any shared term | 7438 | 408 | 7030 | 5471 | 10667 | 8.4 | 356 (14%) | 34 |
| 1: top 3 per memory | 3757 | 186 | 3571 | 2138 | 7334 | 5.8 | 356 (14%) | 20 |
| 2: X = 5% | 4074 | 408 | 3666 | 2780 | 7976 | 6.3 | 581 (23%) | 20 |
| 3: 2+ terms, or a name | 1071 | 408 | 663 | 487 | 5683 | 4.5 | 1746 (69%) | 20 |
| 4: no generic words | 5465 | 408 | 5057 | 3808 | 9004 | 7.1 | 582 (23%) | 28 |
| 5: rule 3, or one word and similarity 0.4+ (in the graph) | 4648 | 408 | 4240 | 2742 | 7938 | 6.2 | 566 (22%) | 24 |

## Why rule 5, and why 0.4

- Rules 1 and 2 both keep links through rare words: rule 1 because a rare word gives a higher weight, rule 2 because it removes the frequent words. A person's main themes are their frequent words, so both drop those links (see "pride", "art" and "adoption" in the sample below) and keep weak ones. Rule 2 also leaves more memories without a term link.
- Rule 3 is the cleanest and uses no similarity, but it leaves most memories without a term link.
- Rule 4 removes few links, and not the weak ones through words such as "photo".
- Rule 5 keeps the links of rule 3 and adds one-word links only between memories that are also related in meaning.

The value has to stay below the topic threshold (0.5). At 0.5 and above, most kept links are pairs that already have a topic link, so the rule adds few new pairs. All 20 speakers:

| similarity at least | term links | also a topic link | new pairs through one shared word |
|---|---|---|---|
| 0.3 | 6125 | 1800 (29%) | 3685 |
| 0.4 (chosen) | 4648 | 1790 (39%) | 2255 |
| 0.5 | 3061 | 1719 (56%) | 790 |
| 0.6 | 1832 | 1181 (64%) | 122 |

In Caroline's sample of 15 links, the one-word links that look right ("pride", "adoption", the art show) score 0.43 or more, and the ones that look weak ("home", "kid", "friend") score 0.31 or less. 0.4 sits between them. That was judged by eye on 15 links, not tuned, and some links above 0.4 are still loose ("life", "peace"). The ratings in `review_links.csv` are the way to check it.

Limit: with rule 5 the term links partly depend on the same similarity as the topic links, so the two link types are not fully independent.

## The same 15 links under each rule

15 random "any shared term" links of Caroline (seed 0).

| memory A | memory B | shared terms | topic similarity | kept by 1 | kept by 2 | kept by 3 | kept by 4 | kept by 5 |
|---|---|---|---|---|---|---|---|---|
| Caroline is planning to continue her education and explore career options in counseling or mental health to support those with similar issues. | Caroline is considering a career in counseling and mental health to help others. | career; counseling; health | 0.70 | yes | yes | yes | yes | yes |
| Caroline has known her friends for 4 years, since moving from her home country, and values their love and help, especially after a tough breakup. | Caroline sees adoption as a way to share her love and provide a safe, loving home for kids in need. | home | 0.31 | yes | yes | - | yes | - |
| Caroline treasures a hand-painted bowl made by a friend for her 18th birthday, which reminds her of art and self-expression. | Caroline uses art to express her feelings and explore her gender identity. | art | 0.44 | - | - | - | yes | yes |
| Caroline's motivation to pursue counseling comes from her own journey, the support she received, and the positive impact counseling had on her life. | Caroline appreciates the importance of friendship and compassion in her life and is lucky to have friends and family helping with her transition. | life | 0.51 | yes | yes | - | - | yes |
| Caroline is creating a library for when she has kids, as she looks forward to reading to them and opening up their minds. | Caroline is involved in organizing a talent show for the kids at the youth center. | kid | 0.26 | - | - | - | yes | - |
| Caroline appreciates the importance of friendship and compassion in her life and is lucky to have friends and family helping with her transition. | Caroline expresses appreciation for her friendship with Melanie. | friendship | 0.65 | yes | yes | - | yes | yes |
| Caroline's friends and family have been there for her every step of the way, providing love, guidance, and acceptance during her transition. | Caroline received invaluable help from friends, family, and role models during the process of finding acceptance. | friend | 0.57 | - | - | - | - | yes |
| Caroline's favorite guiding book is 'Becoming Nicole' by Amy Ellis Nutt, a true story about a trans girl and her family that gave her hope and connection. | According to 'Becoming Nicole,' Caroline learned the importance of self-acceptance, finding support, and the existence of hope and love. | hope; becoming nicole | 0.49 | yes | yes | yes | yes | yes |
| Caroline mentioned the importance of finding peace and mental health through expressions of authentic self. | Caroline finds nature refreshing and discussed how it can bring peace. | peace | 0.50 | yes | yes | - | - | yes |
| Caroline expressed pride in the courage to transition, finding freedom in expressing herself authentically. | Caroline and her activist group participated in a pride parade last weekend to celebrate love and diversity. | pride | 0.43 | - | - | - | yes | yes |
| Caroline and her mentee had a great time at the LGBT pride event the previous month. | Caroline attended a pride parade recently and felt inspired by the community's energy and support for LGBTQ rights. | pride | 0.52 | - | - | - | yes | yes |
| Caroline is planning an LGBTQ art show with her paintings for next month. | Caroline's art focuses on expressing her trans experience and educating others about the trans community. | art | 0.60 | - | - | - | yes | yes |
| Caroline represents inclusivity and diversity in her art and uses it to advocate for the LGBTQ+ community. | Caroline has been creating art since the age of 17. | art | 0.30 | - | - | - | yes | - |
| Caroline spends time with friends biking and exploring nature. | Caroline's relationships have changed due to her journey, some friends were not able to handle the changes. | friend | 0.19 | - | - | - | - | - |
| Caroline sees adoption as a way to share her love and provide a safe, loving home for kids in need. | Caroline recommends doing research, preparing emotionally, and gathering necessary documents when starting the adoption process. | adoption | 0.60 | - | - | - | yes | yes |

## The photo example

The link a reviewer found weak (Deborah, conv-48).

| memory A | memory B | shared terms | topic similarity | kept by 1 | kept by 2 | kept by 3 | kept by 4 | kept by 5 |
|---|---|---|---|---|---|---|---|---|
| Deborah shared a photo of a new yoga pose called Tree Pose during the conversation. | Deborah looked through her mother's photos with her friends and found it sweet and nostalgic. | photo | 0.31 | - | - | - | yes | - |
