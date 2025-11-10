# Importiamo tutte le librerie necessarie per la nostra analisi
import numpy as np              # Per operazioni matematiche e manipolazione di array
import pandas as pd             # Per la gestione e analisi dei dati in formato tabellare
import matplotlib.pyplot as plt # Per creazione di grafici
import seaborn as sns           # Per visualizzazioni statistiche avanzate
import joblib                   # Per salvare i modelli
import os                       # Per gestione file e directory

# Librerie specifiche per machine learning da scikit-learn
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.metrics import mean_squared_error, r2_score

# Modelli di classificazione e regressione
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans, DBSCAN

# Per pattern mining
from mlxtend.frequent_patterns import apriori, association_rules

# Per ignorare i warning (opzionale)
import warnings
warnings.filterwarnings('ignore')

# Helper: salva la figura corrente (non chiude per permettere accumulo se necessario)
def save_current_fig(name=None, dpi=150):
    if not os.path.exists("img"):
        os.makedirs("img")
    fig = plt.gcf()
    if name is None:
        name = f"fig_{len(os.listdir('img'))+1}"
    if not name.lower().endswith(".png"):
        name = f"{name}.png"
    path = os.path.join("img", name)
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    print(f"Salvata: {path}")
    # Non chiudere qui, per evitare problemi con figure multiple; chiudi manualmente se necessario

# Funzione per caricare e preparare i dati
def load_and_prepare_data(file_path="titanic.csv"):
    """
    Carica il dataset del Titanic e crea nuove feature
    """
    try:
        df = pd.read_csv(file_path)
        print(f"Dataset caricato con successo: {df.shape[0]} righe e {df.shape[1]} colonne")
        
        # Create new features
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
        df['HasCabin'] = df['Cabin'].notnull().astype(int)

        # Extract Title from Name
        df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
        df['Title'] = df['Title'].replace(['Mlle', 'Ms'], 'Miss')
        df['Title'] = df['Title'].replace(['Mme', 'Lady', 'Countess', 'Dona'], 'Mrs')
        df['Title'] = df['Title'].replace(['Capt', 'Col', 'Major', 'Dr', 'Rev', 'Jonkheer', 'Don', 'Sir'], 'Rare')

        # Drop unused columns
        df = df.drop(['Name', 'Ticket', 'Cabin'], axis=1)
        
        return df
    except FileNotFoundError:
        print(f"Errore: Il file {file_path} non è stato trovato.")
        return None
    except Exception as e:
        print(f"Errore durante il caricamento dei dati: {e}")
        return None

# Funzione per analizzare la qualità dei dati
def analyze_data_quality(df):
    """
    Analizza la qualità dei dati: valori mancanti, duplicati, colonne costanti
    """
    if df is None:
        return
    
    print("\n=== ANALISI QUALITÀ DEI DATI ===")
    
    # Missing values
    missing = df.isnull().sum()
    print("\nValori mancanti:")
    print(missing[missing > 0])
    
    # Duplicates
    duplicates = df.duplicated().sum()
    print(f"\nRighe duplicate: {duplicates}")
    
    # Columns with same value
    constant_cols = [col for col in df.columns if df[col].nunique() == 1]
    print(f"\nColonne con valore costante: {constant_cols}")
    
    return missing

# Funzione per visualizzare distribuzioni (fixato per evitare immagini bianche)
def plot_distributions(df):
    """
    Crea grafici per visualizzare le distribuzioni delle variabili numeriche
    """
    if df is None:
        return
    
    print("\n=== VISUALIZZAZIONE DISTRIBUZIONI ===")
    
    # Numeric distributions - Plot manuale per evitare problemi con pandas.hist
    num_df = df.select_dtypes(include=['int64', 'float64'])
    if num_df.shape[1] == 0:
        print("Nessuna colonna numerica trovata per gli istogrammi.")
    else:
        n_cols = 3
        n_plots = num_df.shape[1]
        n_rows = max(1, (n_plots + n_cols - 1) // n_cols)
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
        
        # Flatten axes per accesso facile
        axes_flat = axes.flatten() if n_rows * n_cols > 1 else [axes] if n_plots == 1 else axes
        
        for i, col in enumerate(num_df.columns):
            ax = axes_flat[i]
            ax.hist(num_df[col].dropna(), bins=20, color='skyblue', edgecolor='black')
            ax.set_title(col)
            ax.set_xlabel('Valori')
            ax.set_ylabel('Frequenza')
        
        # Nascondi assi vuoti
        for j in range(n_plots, len(axes_flat)):
            axes_flat[j].set_visible(False)
        
        plt.suptitle("Istogrammi delle Variabili Numeriche")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        save_current_fig("hist_numerical")
    
    # Boxplots - Uno per figura per evitare sovraffollamento, ma combinati in una
    numerical_columns = ['Age', 'Fare', 'SibSp', 'Parch']
    existing_cols = [c for c in numerical_columns if c in df.columns]
    if len(existing_cols) == 0:
        print("Nessuna delle colonne Age/Fare/SibSp/Parch trovata per boxplot.")
        return
    
    n_box = len(existing_cols)
    fig, axes = plt.subplots(n_box, 1, figsize=(8, 4 * n_box))
    axes = [axes] if n_box == 1 else axes
    
    for i, col in enumerate(existing_cols):
        sns.boxplot(data=df, y=col, palette='Set2', ax=axes[i])
        axes[i].set_title(f'Boxplot per {col}')
        axes[i].set_xlabel('Valori')
        axes[i].set_ylabel(col)
    
    plt.tight_layout()
    save_current_fig("boxplots_numerical")

# Funzione per gestire i valori mancanti
def handle_missing_values(df):
    """
    Gestisce i valori mancanti nel dataset
    """
    if df is None:
        return None
    
    print("\n=== GESTIONE VALORI MANCANTI ===")
    
    df_clean = df.copy()
    
    # Gestione Age: imputa con la mediana per classe e sesso
    if df_clean['Age'].isnull().sum() > 0:
        # Strategia più efficiente: mediana per gruppi di Pclass e Sex
        age_median = df_clean.groupby(['Pclass', 'Sex'])['Age'].transform('median')
        df_clean['Age'] = df_clean['Age'].fillna(age_median)
        # Se ci sono ancora valori mancanti, usa la mediana generale
        df_clean['Age'] = df_clean['Age'].fillna(df_clean['Age'].median())
        print(f"Valori mancanti in Age imputati con la mediana per classe e sesso")
    
    # Gestione Embarked: imputa con la moda
    if df_clean['Embarked'].isnull().sum() > 0:
        embarked_mode = df_clean['Embarked'].mode()[0]
        df_clean['Embarked'] = df_clean['Embarked'].fillna(embarked_mode)
        print(f"Valori mancanti in Embarked imputati con la moda: {embarked_mode}")
    
    # Gestione Fare: imputa con la mediana per classe
    if df_clean['Fare'].isnull().sum() > 0:
        fare_median = df_clean.groupby('Pclass')['Fare'].transform('median')
        df_clean['Fare'] = df_clean['Fare'].fillna(fare_median)
        print(f"Valori mancanti in Fare imputati con la mediana per classe")
    
    # Verifica valori mancanti rimanenti
    remaining_missing = df_clean.isnull().sum()
    if remaining_missing.sum() > 0:
        print("\nValori mancanti rimanenti:")
        print(remaining_missing[remaining_missing > 0])
    else:
        print("\nNessun valore mancante rimanente nel dataset")
    
    return df_clean

# Funzione per analizzare correlazioni
def analyze_correlations(df, threshold=0.9):
    """
    Analizza le correlazioni tra le variabili numeriche
    """
    if df is None:
        return None
    
    print("\n=== ANALISI CORRELAZIONI ===")
    
    # Create a correlation matrix
    corr = df.corr(numeric_only=True)
    
    # Find the columns with high correlation
    high_corr_pairs = []
    for i in range(len(corr.columns)):
        for j in range(i+1, len(corr.columns)):
            if abs(corr.iloc[i, j]) > threshold:
                high_corr_pairs.append((corr.columns[i], corr.columns[j], corr.iloc[i, j]))
    
    if high_corr_pairs:
        print(f"\nCoppie di variabili con correlazione > {threshold}:")
        for var1, var2, corr_val in high_corr_pairs:
            print(f"  {var1} e {var2}: {corr_val:.3f}")
    else:
        print(f"\nNessuna coppia di variabili con correlazione > {threshold}")
    
    # Plot the correlation matrix
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='viridis', annot_kws={'size': 10},
                cbar_kws={'shrink': 0.8}, linewidths=0.5, square=True)
    plt.title("Matrice di Correlazione", fontsize=16)
    save_current_fig("correlation_heatmap")
    
    # Correlazione con la variabile target (Survived)
    if 'Survived' in df.columns:
        corr_target = corr['Survived'].sort_values(ascending=False)
        print("\nCorrelazione con Survived:")
        print(corr_target)
    
    return corr

# Funzione per feature engineering
def feature_engineering(df):
    """
    Crea nuove feature e trasforma quelle esistenti
    """
    if df is None:
        return None
    
    print("\n=== FEATURE ENGINEERING ===")
    
    df_eng = df.copy()
    
    # Log transformation per Fare
    if 'Fare' in df_eng.columns:
        df_eng['log_Fare'] = np.log1p(df_eng['Fare'])
        print("Aggiunta trasformazione logaritmica di Fare")
    
    # One-hot encoding per variabili categoriche
    categorical_cols = df_eng.select_dtypes(include=['object']).columns
    if len(categorical_cols) > 0:
        df_eng = pd.get_dummies(df_eng, columns=categorical_cols, drop_first=True)
        print(f"One-hot encoding applicato a: {list(categorical_cols)}")
    
    return df_eng

# Funzione per clustering
def perform_clustering(df, features=['Age', 'Fare', 'Pclass', 'SibSp', 'Parch']):
    """
    Esegue clustering K-Means e DBSCAN
    """
    if df is None:
        return None
    
    print("\n=== CLUSTERING ===")
    
    # Prepara i dati
    df_clust = df[features].dropna()
    print(f"Dati per clustering: {df_clust.shape[0]} righe, {df_clust.shape[1]} colonne")
    
    # Normalizza
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_clust)
    
    # K-Means
    print("\nK-Means Clustering:")
    
    # Trova k ottimale con metodo del gomito
    inertia = []
    k_range = range(1, 11)
    
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertia.append(km.inertia_)
    
    # Plot elbow curve
    plt.figure()
    plt.plot(k_range, inertia, marker='o')
    plt.title('Metodo del Gomito per K Ottimale')
    plt.xlabel('Numero di cluster')
    plt.ylabel('Inerzia')
    save_current_fig("elbow_plot")
    
    # Applica K-Means con k=3
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df_clust['kmeans_cluster'] = kmeans.fit_predict(X_scaled)
    
    # Statistiche dei cluster
    print("\nStatistiche dei cluster K-Means:")
    print(df_clust.groupby('kmeans_cluster').mean())
    
    # DBSCAN
    print("\nDBSCAN Clustering:")
    
    # Stima epsilon
    neigh = NearestNeighbors(n_neighbors=5)
    nbrs = neigh.fit(X_scaled)
    distances, _ = nbrs.kneighbors(X_scaled)
    
    # Plot k-distance
    distances = np.sort(distances[:, 4])
    plt.figure()
    plt.plot(distances)
    plt.title("Grafico K-distance per DBSCAN")
    plt.xlabel("Punti")
    plt.ylabel("Distanza al 5° vicino")
    save_current_fig("k_distance_plot")
    
    # Applica DBSCAN
    db = DBSCAN(eps=0.5, min_samples=5)
    df_clust['dbscan_cluster'] = db.fit_predict(X_scaled)
    
    # Statistiche dei cluster
    print("\nDistribuzione cluster DBSCAN:")
    print(df_clust['dbscan_cluster'].value_counts())
    
    # Visualizzazione con PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    # K-Means plot
    plt.figure()
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=df_clust['kmeans_cluster'], palette='Set2')
    plt.title("K-Means Clustering (2D PCA)")
    save_current_fig("kmeans_pca")
    
    # DBSCAN plot
    plt.figure()
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=df_clust['dbscan_cluster'], palette='Set1')
    plt.title("DBSCAN Clustering (2D PCA)")
    save_current_fig("dbscan_pca")
    
    return df_clust

# Funzione per classificazione
def perform_classification(df):
    """
    Esegue classificazione con diversi algoritmi
    """
    if df is None or 'Survived' not in df.columns:
        print("Errore: dataset non valido o mancanza della variabile target 'Survived'")
        return None
    
    print("\n=== CLASSIFICAZIONE ===")
    
    # Prepara i dati
    df_class = df.copy()
    
    # Gestisci valori mancanti
    df_class = df_class.dropna()
    
    # One-hot encoding per variabili categoriche
    categorical_cols = df_class.select_dtypes(include=['object']).columns
    if len(categorical_cols) > 0:
        df_class = pd.get_dummies(df_class, columns=categorical_cols, drop_first=True)
    
    # Split X e y
    X = df_class.drop('Survived', axis=1)
    y = df_class['Survived']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set: {X_train.shape[0]} esempi, Test set: {X_test.shape[0]} esempi")
    
    # Dizionario per salvare i risultati
    results = {}
    
    # Decision Tree
    tree = DecisionTreeClassifier(random_state=42)
    tree.fit(X_train, y_train)
    
    y_pred_tree = tree.predict(X_test)
    results['Decision Tree'] = {
        'accuracy': accuracy_score(y_test, y_pred_tree),
        'report': classification_report(y_test, y_pred_tree)
    }
    
    print("\nDecision Tree:")
    print(f"Accuracy: {results['Decision Tree']['accuracy']:.4f}")
    print(results['Decision Tree']['report'])
    
    # K-Nearest Neighbors (KNN)
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    
    y_pred_knn = knn.predict(X_test)
    results['KNN'] = {
        'accuracy': accuracy_score(y_test, y_pred_knn),
        'report': classification_report(y_test, y_pred_knn)
    }
    
    print("\nKNN:")
    print(f"Accuracy: {results['KNN']['accuracy']:.4f}")
    print(results['KNN']['report'])
    
    # Naive Bayes
    nb = GaussianNB()
    nb.fit(X_train, y_train)
    
    y_pred_nb = nb.predict(X_test)
    results['Naive Bayes'] = {
        'accuracy': accuracy_score(y_test, y_pred_nb),
        'report': classification_report(y_test, y_pred_nb)
    }
    
    print("\nNaive Bayes:")
    print(f"Accuracy: {results['Naive Bayes']['accuracy']:.4f}")
    print(results['Naive Bayes']['report'])
    
    # Confusion Matrix per Decision Tree
    cm = confusion_matrix(y_test, y_pred_tree)
    plt.figure()
    ConfusionMatrixDisplay(confusion_matrix=cm).plot()
    plt.title("Matrice di Confusione - Decision Tree")
    save_current_fig("confusion_matrix")
    
    # ROC Curve
    y_proba_tree = tree.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba_tree)
    roc_auc = auc(fpr, tpr)
    
    plt.figure()
    plt.plot(fpr, tpr, label=f'Decision Tree (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], '--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Curva ROC")
    plt.legend()
    save_current_fig("roc_curve")
    
    # Visualizza struttura Decision Tree
    plt.figure(figsize=(12, 6))
    plot_tree(tree, feature_names=X.columns, class_names=["No", "Yes"], filled=True, max_depth=3)
    plt.title("Struttura Decision Tree (profondità max 3)")
    save_current_fig("decision_tree_structure")
    
    return results

# Funzione per pattern mining
def perform_pattern_mining(df):
    """
    Esegue pattern mining con Apriori e regole di associazione
    """
    if df is None:
        return None
    
    print("\n=== PATTERN MINING ===")
    
    # Prepara i dati
    df_pattern = df[['Survived', 'Pclass', 'Sex', 'Embarked']].dropna().copy()
    
    # Converti a stringhe
    df_pattern = df_pattern.astype(str)
    
    # One-hot encode
    df_encoded = pd.get_dummies(df_pattern)
    
    # Trova itemset frequenti
    frequent_itemsets = apriori(df_encoded, min_support=0.1, use_colnames=True)
    
    # Aggiungi lunghezza
    frequent_itemsets['length'] = frequent_itemsets['itemsets'].apply(lambda x: len(x))
    
    print("\nItemset frequenti (ordinati per supporto):")
    print(frequent_itemsets.sort_values(by=['support', 'length'], ascending=False).head(10))
    
    # Genera regole di associazione
    rules = association_rules(frequent_itemsets, metric='confidence', min_threshold=0.6)
    
    # Ordina per lift e confidence
    rules_sorted = rules.sort_values(by=['lift', 'confidence'], ascending=False)
    
    print("\nRegole di associazione (ordinate per lift):")
    print(rules_sorted[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(10))
    
    # Visualizzazioni - Controlla se ci sono regole prima di plot
    if not rules.empty:
        plt.figure()
        sns.histplot(rules['confidence'], bins=10, kde=False)
        plt.title("Distribuzione Confidence")
        plt.xlabel("Confidence")
        save_current_fig("hist_confidence")
        
        plt.figure()
        sns.histplot(rules['lift'], bins=10, kde=False)
        plt.title("Distribuzione Lift")
        plt.xlabel("Lift")
        save_current_fig("hist_lift")
        
        # Scatter plot confidence vs lift
        plt.figure()
        sns.scatterplot(data=rules, x='confidence', y='lift', size='support', hue='support', sizes=(20, 200))
        plt.title("Regole: Confidence vs Lift")
        save_current_fig("scatter_conf_lift")
    else:
        print("Nessuna regola di associazione generata; skip visualizzazioni.")
    
    # Mostra le top regole
    print("\nTop 5 regole per lift:")
    top_rules = rules.sort_values('lift', ascending=False).head(5)
    for _, row in top_rules.iterrows():
        print(f"{set(row['antecedents'])} => {set(row['consequents'])} | Lift={row['lift']:.2f}")
    
    return rules

# Funzione per regressione
def perform_regression(df, target='Fare'):
    """
    Esegue regressione con diversi algoritmi
    """
    if df is None or target not in df.columns:
        print(f"Errore: dataset non valido o mancanza della variabile target '{target}'")
        return None
    
    print(f"\n=== REGRESSIONE (target: {target}) ===")
    
    # Prepara i dati
    df_reg = df.copy()
    
    # Gestisci valori mancanti
    df_reg = df_reg.dropna()
    
    # One-hot encoding per variabili categoriche
    categorical_cols = df_reg.select_dtypes(include=['object']).columns
    if len(categorical_cols) > 0:
        df_reg = pd.get_dummies(df_reg, columns=categorical_cols, drop_first=True)
    
    # Split X e y
    X = df_reg.drop(target, axis=1)
    y = df_reg[target]
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set: {X_train.shape[0]} esempi, Test set: {X_test.shape[0]} esempi")
    
    # Dizionario per salvare i risultati
    results = {}
    
    # Linear Regression
    reg = LinearRegression()
    reg.fit(X_train, y_train)
    
    y_pred = reg.predict(X_test)
    results['Linear Regression'] = {
        'r2': r2_score(y_test, y_pred),
        'mse': mean_squared_error(y_test, y_pred)
    }
    
    print("\nLinear Regression:")
    print(f"R²: {results['Linear Regression']['r2']:.4f}")
    print(f"MSE: {results['Linear Regression']['mse']:.4f}")
    
    # Feature importance
    coef_df = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': reg.coef_
    }).sort_values(by='Coefficient', ascending=False)
    
    print("\nTop 5 coefficienti:")
    print(coef_df.head(5))
    
    # Ridge
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    
    y_pred_ridge = ridge.predict(X_test)
    results['Ridge'] = {
        'r2': r2_score(y_test, y_pred_ridge),
        'mse': mean_squared_error(y_test, y_pred_ridge)
    }
    
    print("\nRidge Regression:")
    print(f"R²: {results['Ridge']['r2']:.4f}")
    print(f"MSE: {results['Ridge']['mse']:.4f}")
    
    # Lasso
    lasso = Lasso(alpha=0.1)
    lasso.fit(X_train, y_train)
    
    y_pred_lasso = lasso.predict(X_test)
    results['Lasso'] = {
        'r2': r2_score(y_test, y_pred_lasso),
        'mse': mean_squared_error(y_test, y_pred_lasso)
    }
    
    print("\nLasso Regression:")
    print(f"R²: {results['Lasso']['r2']:.4f}")
    print(f"MSE: {results['Lasso']['mse']:.4f}")
    
    # Decision Tree Regressor
    tree = DecisionTreeRegressor(max_depth=5, random_state=42)
    tree.fit(X_train, y_train)
    
    y_pred_tree = tree.predict(X_test)
    results['Decision Tree'] = {
        'r2': r2_score(y_test, y_pred_tree),
        'mse': mean_squared_error(y_test, y_pred_tree)
    }
    
    print("\nDecision Tree Regressor:")
    print(f"R²: {results['Decision Tree']['r2']:.4f}")
    print(f"MSE: {results['Decision Tree']['mse']:.4f}")
    
    # Visualizzazioni
    plt.figure()
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel(f"Actual {target}")
    plt.ylabel(f"Predicted {target}")
    plt.title("Prediction vs Actual")
    save_current_fig("pred_vs_actual")
    
    # Residui
    residuals = y_test - y_pred
    plt.figure()
    sns.histplot(residuals, bins=20, kde=True)
    plt.title("Istogramma dei Residui")
    save_current_fig("residuals_hist")
    
    return results

# Funzione principale (rimossa duplicazione e save_all_figures non necessario)
def main():
    """
    Funzione principale che esegue l'analisi completa
    """
    print("=== ANALISI DATASET TITANIC ===")
    
    # Carica e prepara i dati
    df = load_and_prepare_data("titanic.csv")
    if df is None:
        return
    
    # Analizza qualità dei dati
    missing = analyze_data_quality(df)
    
    # Visualizza distribuzioni
    plot_distributions(df)
    
    # Gestisci valori mancanti
    df_clean = handle_missing_values(df)
    
    # Analizza correlazioni
    analyze_correlations(df_clean)
    
    # Feature engineering
    df_eng = feature_engineering(df_clean)
    
    # Salva dataset pulito
    if df_eng is not None:
        df_eng.to_csv("titanic_cleaned.csv", index=False)
        print("\nDataset pulito salvato come 'titanic_cleaned.csv'")
    
    # Clustering
    df_clust = perform_clustering(df_clean)
    
    # Classificazione
    results_class = perform_classification(df_clean)
    
    # Pattern mining
    rules = perform_pattern_mining(df_clean)
    
    # Regressione
    results_reg = perform_regression(df_clean, target='Fare')
    
    print("\n=== ANALISI COMPLETATA ===")
    # Chiudi tutte le figure aperte alla fine per liberare memoria
    plt.close('all')

# Esegui il programma se il file viene eseguito direttamente
if __name__ == "__main__":
    main()