# Error analysis (142 errors, final model)

Draft categories (simple rules) changed in review: 51 of 142 (51 by LLM).
The author checked the 51 changed categories and agreed with 51.

| category                                    |   laptops |   premium fashion |   restaurants |   total |
|:--------------------------------------------|----------:|------------------:|--------------:|--------:|
| total                                       |        45 |                52 |            45 |     142 |
| Boundary: too many or too few words         |         9 |                 4 |            13 |      26 |
| Extra: product name, not a feature          |         2 |                17 |             1 |      20 |
| Debatable answer key                        |        12 |                 4 |             4 |      20 |
| Extra: word that is not judged              |         5 |                11 |             4 |      20 |
| Sentiment: other (sarcasm, subtle wording)  |         3 |                 3 |             7 |      13 |
| Sentiment: neutral confused with an opinion |         4 |                 0 |             7 |      11 |
| Missed: other                               |         3 |                 6 |             2 |      11 |
| Extra: verb or action                       |         1 |                 5 |             2 |       8 |
| Missed: multi-word or rare term             |         3 |                 2 |             1 |       6 |
| Missed: verb or action                      |         1 |                 0 |             3 |       4 |
| Sentiment: negation or contrast             |         2 |                 0 |             1 |       3 |

## Examples

### Boundary: too many or too few words (26)
- *Easy to customize setting and even create your own bookmarks.*  correct: `customize setting=positive`, predicted: `setting=positive`
- *Every time I log into the system after a few hours, there is this endlessly frustrating process that I have to go through.*  correct: `log into the system=negative`, predicted: `system=negative`

### Debatable answer key (20)
- *It was important that it was powerful enough to do all of the tasks he needed on the internet, word processing, graphic design and gaming.*  correct: `graphic design=positive`, predicted: `graphic design=neutral`
- *Put a cover on it and is a little better but that is my only complaint.*  correct: `cover=neutral`, predicted: `cover=positive`

### Extra: product name, not a feature (20)
- *I'm hoping the rest of the features will be the signature quality of apple.*  correct: `-`, predicted: `apple=positive`
- *I'm done with WinDoze computers.*  correct: `-`, predicted: `WinDoze=negative`

### Extra: verb or action (8)
- *It works fine, and all the software seems to run pretty well.*  correct: `-`, predicted: `run=positive`
- *We were seated promptly in close proximity to the dance floor.*  correct: `-`, predicted: `seated=positive`

### Extra: word that is not judged (20)
- *I'm hoping the rest of the features will be the signature quality of apple.*  correct: `-`, predicted: `quality of=positive`
- *I have an iPhone, and iPad, so it just made sense to finish off the platform by adding the Mini.*  correct: `-`, predicted: `platform=neutral`

### Missed: multi-word or rare term (6)
- *Fan only comes on when you are playing a game.*  correct: `playing a game=neutral`, predicted: `-`
- *On start up it asks endless questions just so itune can sell you more of their products.*  correct: `itune=negative`, predicted: `-`

### Missed: other (11)
- *I like the Mini Mac it was easy to setup and install, but I am learning as I go and could use a tutorial to learn how to use some of the features I was use to on the PC especially the right mouse click menu.*  correct: `tutorial=neutral`, predicted: `-`
- *The sound as mentioned earlier isn't the best, but it can be solved with headphones.*  correct: `headphones=neutral`, predicted: `-`

### Missed: verb or action (4)
- *My last laptop was a 17" ASUS gaming machine, which performed admirably, but having since built my own desktop and really settling into the college life, I found myself wanting something smaller and less cumbersome, not to mention that the ASUS had been slowly developing problems ever since I bought it about 4 years ago.*  correct: `performed=positive`, predicted: `-`
- *Speedy delivers, great food, decent prices, and friendly service combine to ensure an enjoyable repast.*  correct: `delivers=positive`, predicted: `-`

### Sentiment: negation or contrast (3)
- *I would have given it 5 starts was it not for the fact that it had Windows 8*  correct: `Windows 8=negative`, predicted: `Windows 8=positive`
- *(but Office can be purchased) IF I ever need a laptop again I am for sure purchasing another Toshiba!!*  correct: `Office=neutral`, predicted: `Office=positive`

### Sentiment: neutral confused with an opinion (11)
- *Its size is ideal and the weight is acceptable.*  correct: `weight=positive`, predicted: `weight=neutral`
- *It just works out of the box and you have a lot of cool software included with the OS.*  correct: `OS=neutral`, predicted: `OS=positive`

### Sentiment: other (sarcasm, subtle wording) (13)
- *This laptop has only 2 USB ports, and they are both on the same side.*  correct: `USB ports=negative`, predicted: `USB ports=neutral`
- *The baterry is very longer.*  correct: `baterry=positive`, predicted: `baterry=neutral`
