import os, argparse, numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score , precision_score, recall_score, f1_score,classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import tensorflow as tf
from tensorflow.keras import layers

def load_and_prepare_data(path, encoding='latin-1'):
    df=pd.read_csv(path, encoding=encoding)
    for col in ['Unnamed: 2','Unnamed: 3','Unnamed: 4']:
        if col in df.columns:
            df=df.drop(columns=col)
        if 'v1' in df.columns and 'v2' in df.columns:
            df=df.rename(columns={'v1':'label','v2':'Text'})
    df['label_enc']=df['label'].map({'ham':0,'spam':1})
    df['Text']=df['Text'].fillna('').astype(str)
    return df

def split_xy(df, test_size=0.5, seed=42):
    x=df['Text'].to_numpy()
    y=df['label_enc'].to_numpy().astype('int32')
    return train_test_split(x,y, test_size=test_size,random_state=seed, stratify=y)
    
def report(y_true, y_pred, title="Results"):
    print(f"\n{title}\n" + "-" * len(title))
    print(f"accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"precision: {precision_score(y_true, y_pred):.4f}")
    print(f"recall   : {recall_score(y_true, y_pred):.4f}")
    print(f"f1-score : {f1_score(y_true, y_pred):.4f}")
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, digits=4))

# --------------------------
# Baseline: TF-IDF + NB
# --------------------------

def run_nb(X_train, y_train, X_test, y_test,ngram_max=1,min_df=1,max_df=1.0,max_features=None, alpha=1.0):
    vectorizer= TfidfVectorizer(ngram_range=(1,ngram_max),min_df=min_df,max_df=max_df,max_features=max_features)
    Xtr=vectorizer.fit_transform(X_train)
    Xte=vectorizer.transform(X_test)

    clf=MultinomialNB(alpha=alpha)
    clf.fit(Xtr, y_train)
    y_pred=clf.predict(Xte)

    report(y_test, y_pred, title="MultinomialNB Results")


# --------------------------
# Keras helpers (shared among multiple deep learning models)
# --------------------------

def make_text_vectorizer(max_tokens=20000, seq_len=50,standardize='lower_and_strip_punctuation'):

    return layers.TextVectorization(
        max_tokens=max_tokens,
        standardize=standardize,
        output_mode='int',
        output_sequence_length=seq_len
    )
def compile_and_fit(model,X_train,y_train,X_val,y_val,epoch=5,batch_size=32,verbose=1):
    history=model.fit(X_train, y_train, epochs=epoch, batch_size=batch_size,
                      validation_data=(X_val, y_val), verbose=verbose)
    return history

def preds_to_binary(model, X, threshold=0.5):
    probs = model.predict(X, verbose=0).ravel()
    return (probs >= threshold).astype('int32')

# --------------------------
# Embedding + AvgPool
# --------------------------

def run_embed(X_train,y_train,X_test,y_test,
              max_tokens=20000, seq_len=50, embed_dim=50, dropout=0.0,lr=1e-3, dense_units=32,
              epochs=5, batch_size=32):

    text_vec=make_text_vectorizer(max_tokens=max_tokens, seq_len=seq_len)
    text_vec.adapt(X_train)

    inputs=layers.Input(shape=(),dtype=tf.string,name='text')
    ids=text_vec(inputs)
    emb=layers.Embedding(input_dim=max_tokens, output_dim=embed_dim, name='emb')(ids)
    x=layers.GlobalAveragePooling1D()(emb)
    if dropout > 0:
        x = layers.Dropout(dropout)(x)
    x = layers.Dense(dense_units, activation='relu')(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    model = keras.Model(inputs, outputs, name="EmbedAvgPool")

    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss=keras.losses.BinaryCrossentropy(),
                  metrics=['accuracy',
                           keras.metrics.Precision(name='prec'),
                           keras.metrics.Recall(name='rec')])
    compile_and_fit(model, X_train, y_train, X_test, y_test, epochs=epochs, batch_size=batch_size)
    y_pred = preds_to_binary(model, X_test)
    report(y_test, y_pred, title="Embedding + GlobalAvgPool")
    return {"model": model}

# --------------------------
# BiLSTM
# --------------------------
def run_bilstm(X_train, y_train, X_test, y_test,
               max_tokens=20000, seq_len=60, embed_dim=128,
               lstm_units=64, dense_units=32, dropout=0.2,
               lr=1e-3, epochs=5, batch_size=32):
   

    text_vec = make_text_vectorizer(max_tokens=max_tokens, seq_len=seq_len)
    text_vec.adapt(X_train)

    inputs = layers.Input(shape=(), dtype=tf.string, name="text")
    ids = text_vec(inputs)
    emb = layers.Embedding(input_dim=max_tokens, output_dim=embed_dim, input_length=seq_len)(ids)
    x = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=True))(emb)
    x = layers.Bidirectional(layers.LSTM(lstm_units))(x)
    if dropout > 0:
        x = layers.Dropout(dropout)(x)
    x = layers.Dense(dense_units, activation='relu')(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    model = keras.Model(inputs, outputs, name="BiLSTM")

    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss=keras.losses.BinaryCrossentropy(),
                  metrics=['accuracy',
                           keras.metrics.Precision(name='prec'),
                           keras.metrics.Recall(name='rec')])

    compile_and_fit(model, X_train, y_train, X_test, y_test, epochs=epochs, batch_size=batch_size)
    y_pred = preds_to_binary(model, X_test)
    report(y_test, y_pred, title="Bidirectional LSTM")
    return {"model": model}

def main():
    parser = argparse.ArgumentParser(description="SMS Spam Classification — choose model & hyperparameters via CLI.")
    parser.add_argument("--csv", type=str, default="spam.csv", help="Path to CSV (UCI SMS dataset).")
    parser.add_argument("--model", type=str, required=True, choices=["nb", "embed", "bilstm", "use"],
                        help="Which model to run.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)

    # NB hyperparams
    parser.add_argument("--ngram-max", type=int, default=1)
    parser.add_argument("--min-df", type=int, default=1)
    parser.add_argument("--max-df", type=float, default=1.0)
    parser.add_argument("--nb-max-features", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=1.0)

    # Shared DL hyperparams
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)

    # Embedding/BiLSTM vectorizer params
    parser.add_argument("--max-tokens", type=int, default=20000)
    parser.add_argument("--seq-len", type=int, default=50)
    parser.add_argument("--embed-dim", type=int, default=128)

    # BiLSTM-only
    parser.add_argument("--lstm-units", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--dense-units", type=int, default=32)

    # USE-only
    parser.add_argument("--use-trainable", type=int, default=0, help="1 to fine-tune USE, else frozen.")
    parser.add_argument("--use-handle", type=str, default="https://tfhub.dev/google/universal-sentence-encoder/4")

    args = parser.parse_args()

    # Reproducibility
    np.random.seed(args.seed)
    try:
       
        tf.random.set_seed(args.seed)
    except Exception:
        pass

    df = load_and_prepare_data(args.csv)
    X_train, X_test, y_train, y_test = split_xy(df, test_size=args.test_size, seed=args.seed)

    if args.model == "nb":
        run_nb(X_train, y_train, X_test, y_test,
               ngram_max=args.ngram_max,
               min_df=args.min_df, max_df=args.max_df,
               max_features=args.nb_max_features,
               alpha=args.alpha)

    elif args.model == "embed":
        run_embed(X_train, y_train, X_test, y_test,
                  max_tokens=args.max_tokens, seq_len=args.seq_len, embed_dim=args.embed_dim,
                  dense_units=args.dense_units, dropout=0.0, lr=args.lr,
                  epochs=args.epochs, batch_size=args.batch_size)

    elif args.model == "bilstm":
        run_bilstm(X_train, y_train, X_test, y_test,
                   max_tokens=args.max_tokens, seq_len=args.seq_len, embed_dim=args.embed_dim,
                   lstm_units=args.lstm_units, dense_units=args.dense_units, dropout=args.dropout,
                   lr=args.lr, epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
