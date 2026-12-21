# Chapter 2: song recommendations with Word2Vec

A playlist is treated as a sentence and each song as a word, so songs that share playlists get similar vectors.
This is Word2Vec, an embedding model, not a large language model.

```bash
pip install -r requirements.txt   # Python 3.12; gensim did not build on 3.15
python recommend_songs.py "Closer"
```

The playlists in `playlists.py` are hand-made by mood (song titles checked against Apple's iTunes Search API).
The data is tiny, so the results mostly mirror how I grouped the songs. It shows the technique, not real taste.

## Output
```
Because you like Closer - The Chainsmokers:
  0.95  Golden - HUNTR/X
  0.85  Something Just Like This - The Chainsmokers
  0.79  adore u - Fred again..
  0.78  Miracle - Calvin Harris
  0.75  Roses - The Chainsmokers

Because you like Lose Control - Teddy Swims:
  0.90  back to friends - sombr
  0.90  Die With A Smile - Lady Gaga
  0.89  Ordinary - Alex Warren
  0.87  Too Sweet - Hozier
  0.66  Man I Need - Olivia Dean

Because you like Not Like Us - Kendrick Lamar:
  0.92  Sticky - Tyler, The Creator
  0.86  luther - Kendrick Lamar
  0.80  Anxiety - Doechii
  0.56  I'm Good (Blue) - David Guetta
  0.53  Abracadabra - Lady Gaga
```
