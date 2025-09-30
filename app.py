import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy import stats

# Sistema de memória do agente
class AgentMemory:
    def __init__(self):
        self.analyses = {}
        self.insights = []
        self.conclusions = []
    
    def store_analysis(self, analysis_type, data):
        self.analyses[analysis_type] = data
    
    def add_insight(self, insight):
        if insight not in self.insights:
            self.insights.append(insight)
    
    def generate_conclusions(self, df):
        """Gera conclusões baseadas nas análises armazenadas"""
        conclusions = []
        
        # Conclusões sobre qualidade dos dados
        null_count = df.isnull().sum().sum()
        if null_count == 0:
            conclusions.append("✅ Dataset possui alta qualidade - sem valores nulos")
        else:
            conclusions.append(f"⚠️ Dataset possui {null_count} valores nulos que podem afetar análises")
        
        # Conclusões sobre correlações
        if 'correlations' in self.analyses:
            corr_matrix = self.analyses['correlations']
            strong_corrs = 0
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    if abs(corr_matrix.iloc[i, j]) > 0.7:
                        strong_corrs += 1
            
            if strong_corrs > 0:
                conclusions.append(f"🔗 Encontradas {strong_corrs} correlações fortes - variáveis interdependentes")
            else:
                conclusions.append("🔗 Variáveis são relativamente independentes - baixa correlação")
        
        # Conclusões sobre outliers
        if 'outliers' in self.analyses:
            total_outliers = sum(len(outliers) for outliers in self.analyses['outliers'].values() if outliers is not None)
            outlier_percentage = (total_outliers / len(df)) * 100
            
            if outlier_percentage > 10:
                conclusions.append(f"🎯 Alto nível de outliers ({outlier_percentage:.1f}%) - dados podem ter anomalias")
            elif outlier_percentage > 5:
                conclusions.append(f"🎯 Nível moderado de outliers ({outlier_percentage:.1f}%) - investigar causas")
            else:
                conclusions.append(f"🎯 Baixo nível de outliers ({outlier_percentage:.1f}%) - dados consistentes")
        
        # Conclusões sobre clustering
        if 'clustering' in self.analyses:
            n_clusters = len(np.unique(self.analyses['clustering']))
            conclusions.append(f"📊 Dados podem ser segmentados em {n_clusters} grupos distintos")
        
        # Conclusões sobre variabilidade
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            high_var_cols = []
            for col in numeric_cols:
                cv = df[col].std() / df[col].mean() if df[col].mean() != 0 else 0
                if cv > 1:
                    high_var_cols.append(col)
            
            if high_var_cols:
                conclusions.append(f"📈 Variáveis com alta variabilidade: {', '.join(high_var_cols[:3])}")
        
        self.conclusions = conclusions
        return conclusions

# Inicializar memória do agente
if 'agent_memory' not in st.session_state:
    st.session_state.agent_memory = AgentMemory()

def analyze_data_types(df):
    """Analisa tipos de dados detalhadamente"""
    analysis = {}
    
    for col in df.columns:
        col_info = {
            'tipo': str(df[col].dtype),
            'nulos': df[col].isnull().sum(),
            'unicos': df[col].nunique()
        }
        
        if df[col].dtype in ['int64', 'float64']:
            col_info.update({
                'min': df[col].min(),
                'max': df[col].max(),
                'media': df[col].mean(),
                'mediana': df[col].median(),
                'desvio_padrao': df[col].std(),
                'variancia': df[col].var()
            })
        else:
            # Valores mais frequentes
            top_values = df[col].value_counts().head(3)
            col_info['mais_frequentes'] = dict(top_values)
        
        analysis[col] = col_info
    
    return analysis

def detect_temporal_patterns(df):
    """Detecta padrões temporais"""
    date_cols = []
    
    for col in df.columns:
        if df[col].dtype == 'object':
            # Tenta converter para datetime
            try:
                pd.to_datetime(df[col].head(10))
                date_cols.append(col)
            except:
                pass
    
    return date_cols

def detect_outliers(df, column):
    """Detecta outliers usando IQR"""
    if df[column].dtype not in ['int64', 'float64']:
        return None, None
    
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    return outliers, (lower_bound, upper_bound)

def perform_clustering(df):
    """Realiza clustering nos dados numéricos"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) < 2:
        return None, None
    
    # Preparar dados
    data = df[numeric_cols].dropna()
    if len(data) < 10:
        return None, None
    
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)
    
    # K-means com 3 clusters
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(scaled_data)
    
    return clusters, data

def calculate_correlations(df):
    """Calcula matriz de correlação"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) < 2:
        return None
    
    return df[numeric_cols].corr()

def create_correlation_heatmap(corr_matrix):
    """Cria heatmap de correlação"""
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax)
    ax.set_title('Matriz de Correlação')
    plt.tight_layout()
    return fig

def create_scatter_plot(df, x_col, y_col):
    """Cria gráfico de dispersão"""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(df[x_col], df[y_col], alpha=0.6)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(f'Relação entre {x_col} e {y_col}')
    
    # Linha de tendência
    z = np.polyfit(df[x_col].dropna(), df[y_col].dropna(), 1)
    p = np.poly1d(z)
    ax.plot(df[x_col], p(df[x_col]), "r--", alpha=0.8)
    
    plt.tight_layout()
    return fig

def answer_question(question, df):
    """Responde perguntas avançadas sobre os dados"""
    question = question.lower()
    memory = st.session_state.agent_memory
    
    if "conclusões" in question or "conclusao" in question or "resumo final" in question:
        # Executar análises para gerar conclusões
        
        # Armazenar correlações
        corr_matrix = calculate_correlations(df)
        if corr_matrix is not None:
            memory.store_analysis('correlations', corr_matrix)
        
        # Armazenar outliers
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outliers_data = {}
        for col in numeric_cols:
            outliers, _ = detect_outliers(df, col)
            outliers_data[col] = outliers
        memory.store_analysis('outliers', outliers_data)
        
        # Armazenar clustering
        clusters, _ = perform_clustering(df)
        if clusters is not None:
            memory.store_analysis('clustering', clusters)
        
        # Gerar conclusões
        conclusions = memory.generate_conclusions(df)
        
        result = "**🧠 CONCLUSÕES DO AGENTE IA:**\n\n"
        result += "Baseado nas análises realizadas, posso concluir que:\n\n"
        
        for i, conclusion in enumerate(conclusions, 1):
            result += f"{i}. {conclusion}\n"
        
        # Adicionar recomendações
        result += "\n**💡 RECOMENDAÇÕES:**\n"
        
        # Recomendações baseadas nas conclusões
        if any("valores nulos" in c for c in conclusions):
            result += "• Considere tratar valores nulos antes de análises avançadas\n"
        
        if any("outliers" in c and "Alto" in c for c in conclusions):
            result += "• Investigue outliers - podem indicar erros ou padrões importantes\n"
        
        if any("correlações fortes" in c for c in conclusions):
            result += "• Use variáveis correlacionadas para modelos preditivos\n"
        
        if any("grupos distintos" in c for c in conclusions):
            result += "• Considere segmentação baseada nos clusters identificados\n"
        
        result += "• Continue monitorando a qualidade dos dados regularmente"
        
        return result
    
    elif "tipos de dados" in question:
        analysis = analyze_data_types(df)
        result = "**Tipos de dados por coluna:**\n"
        for col, info in analysis.items():
            result += f"- {col}: {info['tipo']} ({info['unicos']} valores únicos)\n"
        return result
    
    elif "distribuição" in question:
        return "Selecione uma coluna abaixo para ver sua distribuição."
    
    elif "intervalo" in question or "range" in question:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return "Não há colunas numéricas."
        result = "**Intervalos (min-max):**\n"
        for col in numeric_cols:
            result += f"- {col}: {df[col].min():.2f} a {df[col].max():.2f}\n"
        return result
    
    elif "tendência central" in question or "mediana" in question:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return "Não há colunas numéricas."
        result = "**Medidas de tendência central:**\n"
        for col in numeric_cols:
            result += f"- {col}: Média={df[col].mean():.2f}, Mediana={df[col].median():.2f}\n"
        return result
    
    elif "variabilidade" in question or "desvio" in question:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return "Não há colunas numéricas."
        result = "**Medidas de variabilidade:**\n"
        for col in numeric_cols:
            result += f"- {col}: Desvio padrão={df[col].std():.2f}, Variância={df[col].var():.2f}\n"
        return result
    
    elif "temporal" in question or "tempo" in question:
        date_cols = detect_temporal_patterns(df)
        if date_cols:
            return f"Colunas com padrões temporais detectadas: {', '.join(date_cols)}"
        else:
            return "Nenhum padrão temporal detectado no dataset."
    
    elif "frequentes" in question:
        cat_cols = df.select_dtypes(include=['object']).columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        result = "**Valores mais/menos frequentes:**\n"
        
        # Categóricas
        for col in cat_cols[:2]:
            top_3 = df[col].value_counts().head(3)
            bottom_3 = df[col].value_counts().tail(3)
            result += f"- {col} (mais): {dict(top_3)}\n"
            result += f"- {col} (menos): {dict(bottom_3)}\n"
        
        return result
    
    elif "cluster" in question or "agrupamento" in question:
        clusters, data = perform_clustering(df)
        if clusters is None:
            return "Não foi possível realizar clustering (poucos dados numéricos)."
        
        unique_clusters = np.unique(clusters)
        result = f"**Encontrados {len(unique_clusters)} clusters nos dados:**\n"
        for i in unique_clusters:
            count = np.sum(clusters == i)
            result += f"- Cluster {i}: {count} registros ({count/len(clusters)*100:.1f}%)\n"
        return result
    
    elif "outlier" in question or "atípico" in question:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return "Não há colunas numéricas para detectar outliers."
        
        result = "**Outliers detectados:**\n"
        total_outliers = 0
        for col in numeric_cols:
            outliers, bounds = detect_outliers(df, col)
            if outliers is not None and len(outliers) > 0:
                result += f"- {col}: {len(outliers)} outliers ({len(outliers)/len(df)*100:.1f}%)\n"
                total_outliers += len(outliers)
        
        if total_outliers == 0:
            result += "Nenhum outlier detectado."
        else:
            result += f"\n**Total: {total_outliers} outliers no dataset**"
        
        return result
    
    elif "correlação" in question or "relaciona" in question:
        corr_matrix = calculate_correlations(df)
        if corr_matrix is None:
            return "Não há colunas numéricas suficientes para calcular correlações."
        
        # Encontrar correlações mais fortes
        corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > 0.5:  # Correlação moderada/forte
                    corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_val))
        
        if corr_pairs:
            result = "**Correlações significativas (>0.5):**\n"
            for col1, col2, corr_val in sorted(corr_pairs, key=lambda x: abs(x[2]), reverse=True):
                result += f"- {col1} ↔ {col2}: {corr_val:.3f}\n"
        else:
            result = "Nenhuma correlação forte detectada entre as variáveis."
        
        return result
    
    elif "influência" in question or "influencia" in question:
        corr_matrix = calculate_correlations(df)
        if corr_matrix is None:
            return "Não há colunas numéricas suficientes para analisar influência."
        
        # Calcular influência média de cada variável
        influence_scores = {}
        for col in corr_matrix.columns:
            # Soma das correlações absolutas (excluindo autocorrelação)
            other_corrs = [abs(corr_matrix.loc[col, other_col]) 
                          for other_col in corr_matrix.columns if other_col != col]
            influence_scores[col] = np.mean(other_corrs) if other_corrs else 0
        
        # Ordenar por influência
        sorted_influence = sorted(influence_scores.items(), key=lambda x: x[1], reverse=True)
        
        result = "**Variáveis por nível de influência:**\n"
        result += "(baseado na correlação média com outras variáveis)\n\n"
        
        for i, (var, score) in enumerate(sorted_influence):
            if i < 3:  # Top 3 mais influentes
                result += f"🔴 **{var}**: {score:.3f} (alta influência)\n"
            elif i >= len(sorted_influence) - 3:  # Bottom 3 menos influentes
                result += f"🟢 **{var}**: {score:.3f} (baixa influência)\n"
            else:
                result += f"🟡 **{var}**: {score:.3f} (influência moderada)\n"
        
        # Adicionar interpretação
        most_influential = sorted_influence[0][0]
        least_influential = sorted_influence[-1][0]
        result += f"\n**Interpretação:**\n"
        result += f"• **{most_influential}** tem maior influência sobre outras variáveis\n"
        result += f"• **{least_influential}** tem menor influência sobre outras variáveis"
        
        return result
    
    # Perguntas básicas originais
    elif "quantas linhas" in question:
        return f"O dataset possui {len(df)} linhas/registros."
    elif "quantas colunas" in question:
        return f"O dataset possui {len(df.columns)} colunas: {', '.join(df.columns)}"
    elif "valores nulos" in question:
        null_counts = df.isnull().sum()
        return "Não há valores nulos." if null_counts.sum() == 0 else f"Há {null_counts.sum()} valores nulos."
    elif "resumo" in question:
        return f"Resumo estatístico:\n{df.describe().to_string()}"
    else:
        return "Pergunte sobre: conclusões, tipos de dados, distribuição, intervalo, tendência central, variabilidade, padrões temporais, valores frequentes, agrupamentos, outliers, correlação, influência entre variáveis."

st.title("📊 Upload de Arquivo CSV com Agente IA")

uploaded_file = st.file_uploader("Escolha um arquivo CSV", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    
    st.success(f"Arquivo carregado com sucesso! {len(df)} linhas encontradas.")
    
    # Tabs para organizar o conteúdo
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["📋 Dados", "🤖 Agente IA", "📈 Análise", "🔍 Outliers", "🔗 Correlações", "🧠 Conclusões"])
    
    with tab1:
        st.subheader("Prévia dos dados:")
        st.dataframe(df.head())
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Linhas", len(df))
            st.metric("Colunas", len(df.columns))
        with col2:
            st.write("**Colunas:**")
            st.write(list(df.columns))
    
    with tab2:
        st.subheader("🤖 Pergunte sobre seus dados")
        st.write("Faça perguntas sobre o dataset carregado:")
        
        # Sugestões de perguntas
        st.write("**Exemplos de perguntas:**")
        suggestions = [
            "Quais são suas conclusões sobre os dados?",
            "Quais variáveis têm maior influência?",
            "Como as variáveis estão correlacionadas?",
            "Há outliers nos dados?",
            "Existem agrupamentos nos dados?",
            "Quais os valores mais frequentes?"
        ]
        
        for suggestion in suggestions:
            if st.button(suggestion, key=suggestion):
                answer = answer_question(suggestion, df)
                st.write(f"**Resposta:** {answer}")
        
        # Campo de pergunta personalizada
        user_question = st.text_input("Ou digite sua pergunta:")
        if user_question:
            answer = answer_question(user_question, df)
            st.write(f"**Resposta:** {answer}")
    
    with tab3:
        st.subheader("📈 Análise Detalhada")
        
        # Análise de tipos de dados
        analysis = analyze_data_types(df)
        
        st.write("### Tipos de Dados")
        for col, info in analysis.items():
            with st.expander(f"📊 {col} ({info['tipo']})"):
                st.write(f"**Valores únicos:** {info['unicos']}")
                st.write(f"**Valores nulos:** {info['nulos']}")
                
                if 'media' in info:
                    st.write(f"**Intervalo:** {info['min']:.2f} - {info['max']:.2f}")
                    st.write(f"**Média:** {info['media']:.2f}")
                    st.write(f"**Mediana:** {info['mediana']:.2f}")
                    st.write(f"**Desvio Padrão:** {info['desvio_padrao']:.2f}")
                else:
                    st.write("**Valores mais frequentes:**")
                    for val, count in info['mais_frequentes'].items():
                        st.write(f"- {val}: {count} ocorrências")
        
        # Padrões temporais
        st.write("### Padrões Temporais")
        date_cols = detect_temporal_patterns(df)
        if date_cols:
            st.success(f"Colunas temporais detectadas: {', '.join(date_cols)}")
        else:
            st.info("Nenhum padrão temporal detectado")
    
    with tab4:
        st.subheader("🔍 Detecção de Outliers")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            st.warning("Não há colunas numéricas para detectar outliers.")
        else:
            selected_col = st.selectbox("Escolha uma coluna para analisar outliers:", numeric_cols)
            
            outliers, bounds = detect_outliers(df, selected_col)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total de Outliers", len(outliers) if outliers is not None else 0)
                st.metric("% de Outliers", f"{len(outliers)/len(df)*100:.1f}%" if outliers is not None else "0%")
            
            with col2:
                if bounds:
                    st.write(f"**Limites (IQR):**")
                    st.write(f"Inferior: {bounds[0]:.2f}")
                    st.write(f"Superior: {bounds[1]:.2f}")
            
            # Gráfico boxplot
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.boxplot(df[selected_col].dropna())
            ax.set_title(f'Boxplot de {selected_col} (outliers em pontos)')
            ax.set_ylabel(selected_col)
            st.pyplot(fig)
            
            # Clustering
            st.write("### 🔎 Análise de Clusters")
            clusters, cluster_data = perform_clustering(df)
            if clusters is not None:
                unique_clusters = np.unique(clusters)
                st.success(f"Encontrados {len(unique_clusters)} clusters nos dados")
                
                # Mostrar distribuição dos clusters
                cluster_counts = pd.Series(clusters).value_counts().sort_index()
                st.bar_chart(cluster_counts)
            else:
                st.info("Não foi possível realizar clustering (dados insuficientes)")
    
    with tab5:
        st.subheader("🔗 Análise de Correlações")
        
        corr_matrix = calculate_correlations(df)
        if corr_matrix is None:
            st.warning("Não há colunas numéricas suficientes para calcular correlações.")
        else:
            # Heatmap de correlação
            fig = create_correlation_heatmap(corr_matrix)
            st.pyplot(fig)
            
            # Correlações mais fortes
            st.write("### Correlações Mais Fortes")
            corr_pairs = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    corr_val = corr_matrix.iloc[i, j]
                    if abs(corr_val) > 0.3:
                        corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_val))
            
            if corr_pairs:
                for col1, col2, corr_val in sorted(corr_pairs, key=lambda x: abs(x[2]), reverse=True)[:5]:
                    st.write(f"**{col1} ↔ {col2}:** {corr_val:.3f}")
            else:
                st.info("Nenhuma correlação significativa encontrada.")
            
            # Gráfico de dispersão
            st.write("### Gráfico de Dispersão")
            numeric_cols_list = list(corr_matrix.columns)
            if len(numeric_cols_list) >= 2:
                col1_scatter = st.selectbox("Variável X:", numeric_cols_list, key="x_var")
                col2_scatter = st.selectbox("Variável Y:", numeric_cols_list, key="y_var", index=1)
                
                if col1_scatter != col2_scatter:
                    fig = create_scatter_plot(df, col1_scatter, col2_scatter)
                    st.pyplot(fig)
                    
                    # Mostrar correlação
                    corr_val = corr_matrix.loc[col1_scatter, col2_scatter]
                    st.metric("Correlação", f"{corr_val:.3f}")
            
            # Análise de Influência
            st.write("### 🎯 Análise de Influência entre Variáveis")
            
            # Calcular influência média de cada variável
            influence_scores = {}
            for col in corr_matrix.columns:
                other_corrs = [abs(corr_matrix.loc[col, other_col]) 
                              for other_col in corr_matrix.columns if other_col != col]
                influence_scores[col] = np.mean(other_corrs) if other_corrs else 0
            
            # Criar gráfico de barras da influência
            influence_df = pd.DataFrame(list(influence_scores.items()), 
                                      columns=['Variável', 'Influência Média'])
            influence_df = influence_df.sort_values('Influência Média', ascending=True)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            bars = ax.barh(influence_df['Variável'], influence_df['Influência Média'])
            
            # Colorir barras por nível de influência
            for i, bar in enumerate(bars):
                if influence_df.iloc[i]['Influência Média'] > 0.5:
                    bar.set_color('red')
                elif influence_df.iloc[i]['Influência Média'] > 0.3:
                    bar.set_color('orange')
                else:
                    bar.set_color('green')
            
            ax.set_xlabel('Influência Média (Correlação Absoluta)')
            ax.set_title('Nível de Influência de Cada Variável')
            ax.grid(axis='x', alpha=0.3)
            
            st.pyplot(fig)
            
            # Interpretação
            most_influential = influence_df.iloc[-1]['Variável']
            least_influential = influence_df.iloc[0]['Variável']
            
            col1, col2 = st.columns(2)
            with col1:
                st.success(f"🔴 **Maior influência:** {most_influential}")
            with col2:
                st.info(f"🟢 **Menor influência:** {least_influential}")
    
    with tab6:
        st.subheader("🧠 Conclusões do Agente IA")
        
        if st.button("🔄 Gerar Conclusões Atualizadas", type="primary"):
            # Forçar nova análise
            memory = st.session_state.agent_memory
            
            # Armazenar todas as análises
            corr_matrix = calculate_correlations(df)
            if corr_matrix is not None:
                memory.store_analysis('correlations', corr_matrix)
            
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            outliers_data = {}
            for col in numeric_cols:
                outliers, _ = detect_outliers(df, col)
                outliers_data[col] = outliers
            memory.store_analysis('outliers', outliers_data)
            
            clusters, _ = perform_clustering(df)
            if clusters is not None:
                memory.store_analysis('clustering', clusters)
            
            # Gerar conclusões
            conclusions = memory.generate_conclusions(df)
            
            st.success("Conclusões geradas com sucesso!")
        
        # Mostrar conclusões se existirem
        memory = st.session_state.agent_memory
        if memory.conclusions:
            st.write("### 📊 Análise Geral do Dataset")
            
            for i, conclusion in enumerate(memory.conclusions, 1):
                st.write(f"{i}. {conclusion}")
            
            st.write("### 💡 Recomendações")
            
            # Gerar recomendações baseadas nas conclusões
            recommendations = []
            
            if any("valores nulos" in c for c in memory.conclusions):
                recommendations.append("• Considere tratar valores nulos antes de análises avançadas")
            
            if any("outliers" in c and "Alto" in c for c in memory.conclusions):
                recommendations.append("• Investigue outliers - podem indicar erros ou padrões importantes")
            
            if any("correlações fortes" in c for c in memory.conclusions):
                recommendations.append("• Use variáveis correlacionadas para modelos preditivos")
            
            if any("grupos distintos" in c for c in memory.conclusions):
                recommendations.append("• Considere segmentação baseada nos clusters identificados")
            
            recommendations.append("• Continue monitorando a qualidade dos dados regularmente")
            
            for rec in recommendations:
                st.write(rec)
            
            # Resumo executivo
            st.write("### 📝 Resumo Executivo")
            
            quality_score = 100
            if any("valores nulos" in c for c in memory.conclusions):
                quality_score -= 20
            if any("Alto nível de outliers" in c for c in memory.conclusions):
                quality_score -= 30
            elif any("moderado de outliers" in c for c in memory.conclusions):
                quality_score -= 15
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Qualidade dos Dados", f"{quality_score}%")
            with col2:
                complexity = "Alta" if len(df.columns) > 10 else "Média" if len(df.columns) > 5 else "Baixa"
                st.metric("Complexidade", complexity)
            with col3:
                readiness = "Pronto" if quality_score > 80 else "Requer Limpeza"
                st.metric("Status para Análise", readiness)
        
        else:
            st.info("🔄 Clique no botão acima para gerar conclusões sobre o dataset")
            
            # Prévia do que será analisado
            st.write("**O agente analisará:**")
            st.write("• Qualidade dos dados (valores nulos)")
            st.write("• Correlações entre variáveis")
            st.write("• Presença de outliers")
            st.write("• Padrões de agrupamento")
            st.write("• Variabilidade dos dados")
            st.write("• Recomendações para próximos passos")