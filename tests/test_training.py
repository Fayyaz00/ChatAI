import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import chatbox
import training


def fake_model():
    model = Mock()
    model.save.side_effect = lambda path: Path(path).write_bytes(b'model')
    return model


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.intents = {'intents': [
            {'tag': 'greeting', 'patterns': ['HELLO cats'], 'responses': ['Hi']},
            {'tag': 'bye', 'patterns': ['Bye'], 'responses': ['Goodbye']},
        ]}

    def test_validate_intents(self):
        invalid = [
            {}, {'intents': []}, {'intents': [None]},
            {'intents': [{'tag': 'a', 'patterns': [], 'responses': ['x']}]},
            {'intents': [{'tag': 'a', 'patterns': ['x'], 'responses': [' ']}]},
            {'intents': [self.intents['intents'][0], self.intents['intents'][0]]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'intents.json'
            for data in invalid:
                with self.subTest(data=data):
                    path.write_text(json.dumps(data), encoding='utf-8')
                    with self.assertRaises(training.TrainingError):
                        training.load_intents(path)
            path.write_text(json.dumps(self.intents), encoding='utf-8')
            self.assertEqual(training.load_intents(path), self.intents)

    def test_training_data_is_normalized_and_encoded(self):
        words, classes, inputs, outputs = training.prepare_training_data(
            self.intents, str.split, lambda word: {'cats': 'cat'}.get(word, word))
        self.assertEqual(words, ['bye', 'cat', 'hello'])
        self.assertEqual(classes, ['bye', 'greeting'])
        self.assertCountEqual(list(zip(inputs, outputs)),
                              [([0, 1, 1], [0, 1]), ([1, 0, 0], [1, 0])])

    def test_punctuation_only_pattern_is_rejected(self):
        self.intents['intents'][0]['patterns'] = ['?']
        with self.assertRaisesRegex(training.TrainingError, 'no usable words'):
            training.prepare_training_data(self.intents, str.split, lambda word: word)

    def test_failed_training_does_not_publish(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'intents.json').write_text(json.dumps(self.intents), encoding='utf-8')
            with patch('training.load_intents', return_value=self.intents), \
                 patch('training.prepare_training_data', return_value=(['hello'], ['greeting'], [[1]], [[1]])), \
                 patch('training.build_model') as build, \
                 patch('training.publish_model') as publish:
                build.return_value.fit.side_effect = RuntimeError('training failed')
                # Dependencies are stubbed so this test does not require TensorFlow or NLTK.
                import sys
                from types import ModuleType
                nltk = ModuleType('nltk')
                nltk.word_tokenize = str.split
                stem = ModuleType('nltk.stem')
                stem.WordNetLemmatizer = lambda: Mock(lemmatize=lambda word: word)
                numpy = ModuleType('numpy')
                numpy.array = lambda value: value
                with patch.dict(sys.modules, {'nltk': nltk, 'nltk.stem': stem, 'numpy': numpy}):
                    with self.assertRaisesRegex(RuntimeError, 'training failed'):
                        training.train(path)
                publish.assert_not_called()

    def test_failed_save_or_pointer_switch_preserves_previous_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            training.publish_model(root, ['old'], ['old'], fake_model())
            pointer = root / training.MODEL_DIRECTORY / 'current.json'
            previous = pointer.read_bytes()
            broken = Mock()
            broken.save.side_effect = OSError('save failed')
            with self.assertRaisesRegex(OSError, 'save failed'):
                training.publish_model(root, ['new'], ['new'], broken)
            self.assertEqual(pointer.read_bytes(), previous)
            with patch('training.os.replace', side_effect=OSError('switch failed')):
                with self.assertRaisesRegex(OSError, 'switch failed'):
                    training.publish_model(root, ['new'], ['new'], fake_model())
            self.assertEqual(pointer.read_bytes(), previous)
            generation = json.loads(previous)['generation']
            self.assertTrue((pointer.parent / generation / 'chatbotmodel.h5').is_file())

    def test_successful_publish_selects_complete_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            training.publish_model(root, ['hello'], ['greeting'], fake_model())
            pointer = root / training.MODEL_DIRECTORY / 'current.json'
            generation = pointer.parent / json.loads(pointer.read_text())['generation']
            self.assertTrue(all((generation / name).is_file() for name in training.ARTIFACT_NAMES))

    def test_invalid_pointer_reports_retraining(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pointer = root / training.MODEL_DIRECTORY / 'current.json'
            pointer.parent.mkdir()
            pointer.write_text(json.dumps({'generation': '../other'}), encoding='utf-8')
            with self.assertRaisesRegex(chatbox.StartupError, 'training.py'):
                chatbox.load_chatbot(root)


if __name__ == '__main__':
    unittest.main()
