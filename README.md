# ChatAI

ChatAI is a small command-line chatbot built with NLTK and TensorFlow. It learns to classify messages into predefined categories, called **intents**, using example phrases in `intents.json`. It then randomly selects one of the responses for the predicted intent.

This project is useful for learning about intent classification or building a chatbot around a small set of fixed topics. It does not generate new answers or hold a general-purpose conversation: its behavior depends on the examples and responses you provide.

## Setup

Create and activate a Python virtual environment, then install the dependencies:

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab wordnet
```

Train the model and start the chatbot from the repository directory:

```sh
python training.py
python chatbox.py
```

Training stores model generations in `.chatbot-model/` and selects a generation only after all its files are saved. Existing `words.pkl`, `classes.pkl`, and `chatbotmodel.h5` files remain supported. Retrain after changing `intents.json`. Press Ctrl+C (or send EOF) to exit the chat.

## Example conversation

After training, run `python chatbox.py` and type a message on each line. For example (the labels below are for clarity; the program does not print them):

```text
You: Hello
ChatAI: Hey!
You: xyzzyplugh
ChatAI: I'm not sure how to respond to that.
```

Responses are chosen randomly, and predictions can vary between training runs. Input containing no words from the trained vocabulary uses the fallback response.

## Add an intent

Open `intents.json` and add an object to the `intents` array. For example:

```json
{
  "tag": "thanks",
  "patterns": ["Thanks", "Thank you", "Much appreciated"],
  "responses": ["You're welcome!", "Happy to help!"]
}
```

Give each intent a unique, non-empty `tag`. Add one or more example messages under `patterns` and one or more possible replies under `responses`. Use varied examples to help the model recognize different ways of expressing the intent. Make sure objects in the array are separated by commas and that the file remains valid JSON.

Save the file, run `python training.py` again, then restart `python chatbox.py` to try the new intent. Predictions are not guaranteed, especially with a small set of examples.

## Evaluation examples

`evaluation.json` contains hand-labeled phrases for checking intent predictions, including out-of-scope messages. Each `expected` value is an intent tag; `null` means the desired behavior is the fallback response. These phrases are kept separate from the training patterns in `intents.json`. The evaluation set is small and is not a reliable estimate of real-world performance on its own. There is not yet an automated evaluation command.

## Tests

Run the automated tests without trained model files or TensorFlow:

```sh
python -m unittest discover -s tests -v
```

A full smoke test requires a working TensorFlow installation and the NLTK data above. Run `python training.py`, then `python chatbox.py`; try a greeting, an unknown phrase, and Ctrl+C or EOF to exit.
