# Cultural Dimension Prediction Model
A fine-tuned BERT transformer model for predicting cultural dimensions in text, based on Hofstede's six cultural dimensions and Erin Meyer's eight Culture Map dimensions.

# Overview
This model analyses linguistic and semantic cues in written text (messages, posts, chats) to identify manifesting cultural dimensions. It was developed with application to domains such as cybercriminal activity profiling and cross-cultural communication analysis.
It can predict between 0 and 28 cultural dimensions for any given input text.

# Files
File Description:
- train.py: Fine-tunes BERT on labelled cultural dimension data
- predict.py: Loads the trained model and runs predictions on new text

