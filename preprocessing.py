import nltk
from nltk.tokenize import sent_tokenize,word_tokenize
from gensim.parsing.preprocessing import *
from gensim import corpora
import gensim

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

text = '''
Machine learning is the study of computer algorithms that \
improve automatically through experience. It is seen as a \
subset of artificial intelligence. Machine learning algorithms \
build a mathematical model based on sample data, known as \
training data, in order to make predictions or decisions without \
being explicitly programmed to do so. Machine learning algorithms \
are used in a wide variety of applications, such as email filtering \
and computer vision, where it is difficult or infeasible to develop \
conventional algorithms to perform the needed tasks.
'''

sentences = sent_tokenize(text)
words = word_tokenize(text)

data = []
filters = [lambda x: x.lower(),
           strip_tags,
           strip_punctuation,
           strip_multiple_whitespaces, strip_numeric
           ]
for i in sentences:
    i = preprocess_string(i,filters=filters)
    data.append(i)

corpus = corpora.Dictionary(data)
corpus.patch_with_special_tokens({'PAD': 0, 'UNK': 1})

print(len(text))