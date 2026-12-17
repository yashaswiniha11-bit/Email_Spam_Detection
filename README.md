# Email & SMS Spam Detection Using Machine Learning and Naive Bayes

A beginner-friendly Machine Learning application that classifies messages as **SPAM** or **NOT SPAM** using **TF-IDF** vectorization and **Multinomial Naive Bayes**, complete with an interactive **Gradio** interface.

## Links
- **Live Gradio App (Hugging Face Spaces):** https://huggingface.co/spaces/YashaswiniAchrya/EmailSpamDetection
- **GitHub Repository:** https://github.com/yashaswiniha11-bit/Email_Spam_Detection

## Tech Stack
- Python
- Google Colab
- Pandas & NumPy
- Scikit-learn (`TfidfVectorizer`, `MultinomialNB`)
- Matplotlib & Seaborn
- Gradio

## Workflow Summary
1. Load and inspect the dataset (`spam.csv` — SMS Spam Collection).
2. Clean data by removing missing values and duplicates, mapping labels (`ham` -> `0`, `spam` -> `1`), lowercasing text, and stripping unwanted symbols/punctuation.
3. Convert text into numerical TF-IDF features and split into training and testing sets.
4. Train a Multinomial Naive Bayes classifier and evaluate using Accuracy, Precision, Recall, F1-score, Confusion Matrix, and Classification Report.
5. Serve live predictions through Gradio.
