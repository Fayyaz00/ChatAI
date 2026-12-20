import json
import os
import pickle
import random
import sys
import tempfile
from pathlib import Path


ARTIFACT_NAMES = ('words.pkl', 'classes.pkl', 'chatbotmodel.h5')
MODEL_DIRECTORY = '.chatbot-model'
IGNORE_LETTERS = {'?', '!', '.', ','}


class TrainingError(Exception):
    """An actionable problem with training data or setup."""


def load_intents(path):
    try:
        with Path(path).open(encoding='utf-8') as file:
            data = json.load(file)
    except (OSError, ValueError) as exc:
        raise TrainingError(f'Cannot read intents file: {exc}') from exc
    if not isinstance(data, dict) or not isinstance(data.get('intents'), list) or not data['intents']:
        raise TrainingError('intents.json must contain a non-empty intents list.')
    tags = set()
    for index, intent in enumerate(data['intents'], 1):
        if not isinstance(intent, dict):
            raise TrainingError(f'Intent {index} must be an object.')
        tag = intent.get('tag')
        if not isinstance(tag, str) or not tag.strip():
            raise TrainingError(f'Intent {index} must have a non-empty tag.')
        if tag in tags:
            raise TrainingError(f'Duplicate intent tag: {tag!r}.')
        tags.add(tag)
        for field in ('patterns', 'responses'):
            values = intent.get(field)
            if (not isinstance(values, list) or not values or
                    any(not isinstance(value, str) or not value.strip() for value in values)):
                raise TrainingError(f'Intent {tag!r} must have a non-empty list of non-empty {field}.')
    return data


def prepare_training_data(intents, tokenize, lemmatize):
    documents = []
    vocabulary = set()
    classes = sorted(intent['tag'] for intent in intents['intents'])
    for intent in intents['intents']:
        for pattern in intent['patterns']:
            tokens = [lemmatize(word.lower()) for word in tokenize(pattern)
                      if word not in IGNORE_LETTERS]
            if not tokens:
                raise TrainingError(f"Pattern {pattern!r} in intent {intent['tag']!r} has no usable words.")
            vocabulary.update(tokens)
            documents.append((set(tokens), intent['tag']))
    words = sorted(vocabulary)
    rows = [([int(word in tokens) for word in words],
             [int(tag == label) for label in classes]) for tokens, tag in documents]
    random.shuffle(rows)
    return words, classes, [row[0] for row in rows], [row[1] for row in rows]


def build_model(input_size, class_count):
    from tensorflow.keras.layers import Dense, Dropout, Input
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import SGD

    model = Sequential([
        Input(shape=(input_size,)), Dense(128, activation='relu'), Dropout(0.5),
        Dense(64, activation='relu'), Dropout(0.5),
        Dense(class_count, activation='softmax'),
    ])
    model.compile(loss='categorical_crossentropy',
                  optimizer=SGD(learning_rate=0.01, momentum=0.9, nesterov=True),
                  metrics=['accuracy'])
    return model


def publish_model(directory, words, classes, model):
    """Write a complete generation before atomically selecting it for new chats."""
    root = Path(directory) / MODEL_DIRECTORY
    root.mkdir(exist_ok=True)
    generation = Path(tempfile.mkdtemp(prefix='generation-', dir=root))
    pointer_temp = None
    try:
        for name, value in (('words.pkl', words), ('classes.pkl', classes)):
            with (generation / name).open('wb') as file:
                pickle.dump(value, file)
        model.save(generation / 'chatbotmodel.h5')
        if not all((generation / name).is_file() for name in ARTIFACT_NAMES):
            raise OSError('Model generation is incomplete.')
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=root,
                                         prefix='pointer-', delete=False) as file:
            pointer_temp = Path(file.name)
            json.dump({'generation': generation.name}, file)
        os.replace(pointer_temp, root / 'current.json')
        pointer_temp = None
    finally:
        if pointer_temp is not None:
            pointer_temp.unlink(missing_ok=True)


def train(directory=Path('.')):
    directory = Path(directory)
    intents = load_intents(directory / 'intents.json')
    try:
        import nltk
        import numpy as np
        from nltk.stem import WordNetLemmatizer
        lemmatizer = WordNetLemmatizer()
        words, classes, train_x, train_y = prepare_training_data(
            intents, nltk.word_tokenize, lemmatizer.lemmatize)
    except ImportError as exc:
        raise TrainingError("Missing dependencies. Run 'python -m pip install -r requirements.txt'.") from exc
    except LookupError as exc:
        raise TrainingError("Missing NLTK data. Run 'python -m nltk.downloader punkt punkt_tab wordnet'.") from exc
    model = build_model(len(words), len(classes))
    model.fit(np.array(train_x), np.array(train_y), epochs=500, batch_size=5, verbose=1)
    publish_model(directory, words, classes, model)


def main():
    try:
        train()
    except (TrainingError, ImportError, OSError) as exc:
        print(f'Cannot train chatbot: {exc}', file=sys.stderr)
        return 1
    print('Done')
    return 0


if __name__ == '__main__':
    sys.exit(main())
