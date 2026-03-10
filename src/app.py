# IMPORTS
import pickle
import polars as pl
import plotly.graph_objects as go
import plotly.express as px
import textwrap

from dash import Dash, dcc, html, Input, Output

# LOAD DATA

# Load cancer data with labels
# Parquet only has the 10 chosen features from the model - Limited so we can publish in Plotly Cloud
data = pl.read_parquet("data/processed/dt_input_full.parquet")
labels = pl.read_csv("data/raw/labels.csv")

# Add labels column as categorical
data = data.with_columns(
    labels["Class"].cast(pl.Categorical).alias("labels")
)

# Load treemap pickle
with open("data/processed/viz_df2.pkl", "rb") as f:
    viz_df2 = pickle.load(f)

# Map labels to cancer type
naming_map = {
    "PRAD": "Prostate Adenocarcinoma",
    "LUAD": "Lung Adenocarcinoma",
    "BRCA": "Breast Invasive Carcinoma",
    "KIRC": "Kidney Renal Clear Cell Carcinoma",
    "COAD": "Colon Adenocarcinoma"
}

# Add constant size column so rectangles are equal
viz_df2 = viz_df2.with_columns(
    pl.lit(1).alias("Constant_Size")
)

# Gene blurbs - descriptions to display with hover and selection of genes

# Map genes to their blurbs
gene_blurbs = {
    "EFHD1": "This gene creates a protein that senses calcium in the mitochondria. It is involved in your cell’s metabolism. Altered expression can change the way the mitochondria function and may lead to resistance of apoptosis (programmed cell death).",
    "FASN": "This gene creates a protein called fatty acid synthase, an enzyme that helps build lipids for the cell membrane. When expression of this gene is high, cells are able to build new membrane quickly. This allows cancer cells to grow and multiply rapidly. This gene’s expression is associated with more aggressive cancers.",
    "FZD5": "This gene creates a receptor in the Wnt signaling pathway. This pathway activates genes that promote cell growth and survival. The Wnt pathway is useful as a human embryo grows and develops. Overexpression can allow cancer cells to live longer and survive.",
    "GCNT3": "This gene is involved in the construction of branched structures on the cell’s surface called O-glycans that help the cell adhere to other cells and their environment. When cancer cells have altered O-glycan structures, they can travel more easily from site to site, allowing cancer to spread. The altered O-glycan structure can also help cancer cells evade detection by the immune system.",
    "HKDC1": "This gene creates a protein that regulates glucose metabolism and supports the function of mitochondria. This protein helps cancer cells survive even when they are in an environment with fewer nutrients.",
    "HNF1B": "This gene creates a transcription factor that plays a role in the development of liver, kidney, pancreas, and reproductive organs. It promotes genes that support metabolism and transport in these types of organs. It is associated with ovarian, prostate, and kidney cancers.",
    "KLK4": "This gene creates a protease that is involved in remodeling the extracellular matrix. The extracellular matrix is a network of proteins and carbohydrates that provide structural support. In your teeth, this gene is important for forming enamel. In cancer, it can allow tumors to change the matrix around them as they grow. This helps them invade the areas around them. This gene is associated with prostate, ovarian, and breast cancers.",
    "RDH11": "This gene creates an enzyme called retinol dehydrogenase 11. It converts retinol (a form of vitamin A) to retinaldehyde, an important step in the retinoid metabolism pathway. Retinoid signaling regulates cell development. When this pathway is out of balance due to altered expression of this gene, it can contribute to the formation of cancer.",
    "SFTA3": "The role of this gene is not fully understood. It creates a surfactant protein that is possibly involved in fighting pathogens in the lungs. It is expressed higher in lung cancer than in other types of cancer because this gene is associated specifically with lung tissue.",
    "SHH": "This gene creates a protein called Sonic Hedgehog. No really, it does. Sonic Hedgehog is a signaling protein that tells the cell to grow and divide during embryonic development. In adults, it is usually dormant. When cancer cells express this gene, the Sonic Hedgehog protein tells the cell it is time to grow."
}

# Convert to dataframe 
gene_blurbs_df = pl.DataFrame({"gene": list(gene_blurbs.keys()),"description": list(gene_blurbs.values())})

# Manually insert a <br> tag every 40 characters in the gene description to force the plotly hover plate to add line breaks
gene_blurbs_df = gene_blurbs_df.with_columns(
    pl.col("description").map_elements(
        lambda txt: "<br>".join(textwrap.wrap(txt, width=40)),
        return_dtype=pl.String
    )
)

# Add the corresponding gene description to each row based on the label 
# Join gene blurbs onto viz_df2 where label matches a gene
viz_df2 = viz_df2.with_columns(
    pl.col("Label").map_elements(
        lambda x: next(
            (
                "<br><br>Gene Description: </br>" + gene_blurbs_df["description"][i]
                for i, s in enumerate(gene_blurbs_df["gene"])
                if s in x
            ),
            ""  # default if no match is found
        ),
        return_dtype=pl.Utf8
    ).alias("Description of Gene")
)



# 3D SCATTERPLOT

# Color scheme and gene mapping for 3D Scatterplot

# Colorblind safe colors
color_scheme = [
    "#EE7733",
    "#0077BB",
    "#33BBEE",
    "#EE3377",
    "#009988"
]

# Map colors to specific cancer types for consistency
# Same color for each type every time
cancer_types = data["labels"].unique().to_list()
color_map = {label: color_scheme[i % len(color_scheme)]
             for i, label in enumerate(cancer_types)}

# Map genes to their names
gene_name_map = {
    "gene_5407": "EFHD1",
    "gene_6215": "FASN",
    "gene_6748": "FZD5",
    "gene_6926": "GCNT3",
    "gene_7896": "HKDC1",
    "gene_7964": "HNF1B",
    "gene_9177": "KLK4",
    "gene_14798": "RDH11",
    "gene_15895": "SFTA3",
    "gene_15987": "SHH",
}

# 3d scatterplot function
# Creates Plotly 3D scatter plot for any 3 genes selected
def plot_3d_genes(plot_data, gene_x, gene_y, gene_z):
    # Get gene names from map
    gx = gene_name_map.get(gene_x, gene_x)
    gy = gene_name_map.get(gene_y, gene_y)
    gz = gene_name_map.get(gene_z, gene_z)
    
    fig = go.Figure()
    
    # Only shows categories in data filtered from the node of the tree map
    categories = plot_data["labels"].unique().to_list()

    # Each cancer type will be plotted with their own specified color
    for label in categories:
        subset = plot_data.filter(pl.col("labels") == label)
        fig.add_trace(go.Scatter3d(
            x=subset[gene_x],
            y=subset[gene_y],
            z=subset[gene_z],
            mode='markers',
            name=str(label),
            marker=dict(
                size=4,
                opacity=0.8,
                color=color_map[label], # uses color assigned to cancer type
                line=dict(color='black', width=1) # black border added for better visibility
            ),
            # Hovering will show correct gene names
            hovertemplate=(
                f"{gx}: %{{x}}<br>"
                f"{gy}: %{{y}}<br>"
                f"{gz}: %{{z}}<br>"
                "Class: %{text}<extra></extra>"
            ),
            text=subset['labels']
        ))

    fig.update_layout(
        title = dict(
            text=f"3D Scatterplot of {gx}, {gy}, and {gz}",
            font = dict(size = 24, weight = 'bold'),
        ),
        width = 700,
        height = 700,
        scene=dict(
            xaxis_title=gx,
            yaxis_title=gy,
            zaxis_title=gz
        ),
        # Legend is large for readability
        legend=dict(
            x=5,  
            y=0.85,  
            xanchor='left',  
            yanchor='middle', 
            font=dict(size=17) ,
            itemsizing='constant' 
        ),
        legend_title="Class"
    )
    return fig
    

# TREE MAP

# Treemap function
# Creates Plotly treemap to show the decision tree model
def plot_treemap(viz_df2):
    fig = px.treemap(viz_df2,
                    ids = 'ID',
                    parents = 'Parent',
                    names = 'Label',
                    maxdepth = 2,
                    color = 'Impurity',
                    color_continuous_scale = "viridis", # colorblind safe
                    hover_data = ['Impurity', 'majority_class', 'Description of Gene'],
                    width = 700,
                    height = 800
    ) 
    
    # Styling
    fig.update_traces(
        pathbar = dict(
                       textfont = None,
                       thickness = 26, 
                       side = "bottom"),
        textfont = dict(size=14),
        textposition = 'top left',
        insidetextfont = dict(size = 12, textcase = "word caps"),
        # Hovering displays node information
        hovertemplate =
            "<b>Label: %{label}</b>" +           
            "<br>Most points in this node belong to %{customdata[1]}" +
            "<br>Impurity: %{customdata[0]:.4f}" +  
            "%{customdata[2]}" + 
            "<extra></extra>" ,            
        hoverlabel_font_size = 18,
        marker=dict(cornerradius=5,
                )
        )
    
    # Title
    fig.update_layout(
        title = dict(
            text = "<span style='font-size: 24px; font-weight: bold;'>Interactive Decision Tree (True → top, False → bottom)</span>",
            x = 0.065, 
            xanchor = 'left'
        ),
        margin = dict(t = 50), 
        uniformtext = dict(
            minsize = 8,
            mode = "hide"
        )
    )

    # Instructions
    fig.add_annotation(
        text = "<span style='font-size: 17px;'>Directions: Click on the top node if your gene expression<br>is ≤ the provided threshold or otherwise click on the bottom node.</span><br><span style='font-size: 14px; font-style: italic;'><br>If a node is selected, the 3D scatterplot will only display points belonging to that node</span>",
        xref = "paper", 
        yref = "paper",
        x = 0,
        y = 1,
        xanchor = 'left',
        yanchor = 'top',
        showarrow = False,
        font = dict(size=14),
        align = 'left'
    )

    fig.update_traces(
        domain=dict(x=[0, 1], y=[0, 0.85])
    )

    # Annotation below the treemap for help with navigation
    fig.add_annotation(
        text="The pathbar on the bottom tracks your progression into the decision tree.",
        xref="paper", yref="paper",
        x=0.5, y = -0.1,
        showarrow=False,
        font=dict(size=13, color="black")
    )
    fig.add_annotation(
        text="Click on any of the genes to retrace any steps.",
        xref="paper", yref="paper",
        x=0.5, y = -0.075,
        showarrow=False,
        font=dict(size=13, color="black")
    )

    return fig


# DASH APP LAYOUT

layout = html.Div([

    # Header
    html.Div([
        html.H1("Hide and Seq - Bringing Clarity to Cancer Detection and Identification by Gene Sequence Data​",
            style={
                "font-family": "Open Sans",
                'font-size': '31px'
            }),
        html.H3('''Gene expression data plays a significant role in the millions of cancer diagnoses worldwide.
                    The purpose of Hide and Seq is to classify cancer types based on specific cancer-related gene
                    expressions, via an interpretable model, information on relevant genes, and visualizations of key
                    relationships between genomic data and cancer types.''',
            style={
                "font-family": "Open Sans",
                "font-weight": "normal",
                'font-size': '18px'
            }),
    ], style = {'margin-left': '25px',
                'margin-bottom': '50px'
                }),
    
    html.Div([

        # Decision tree treemap on left side
        html.Div([
            dcc.Graph(id='treemap-plot', figure=plot_treemap(viz_df2), style={'height': '75vh', 
                                                                              'width': '100%',
                                                                              'margin-bottom': '100px'}),
            html.Div([
                html.Span('''Hide and Seq is focused on sharing accessible information and visualizations. All our color palettes are colorblind-friendly,
                            and our code and datasets are open-source and publicly available.'''),
            ], style={
                'font-family': 'Open Sans',
                'font-size': '20px',
                'font-weight': 'bold',
                'text-align': 'center',
                'margin-top': '250px',
                'margin-left': '25px'
            }),
            
            # Data source notes
            html.Div([
                html.Span("The data used to develop Hide and Seq was sourced from "),
                html.A("UC Irvine's Machine Learning Repository ", href="https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq", target="_blank", 
                    style={'color': '#0077BB', 'text-decoration': 'none'}),
                html.Span("and "),
                html.A("The Cancer Genome Atlas ", href="https://www.synapse.org/Synapse:syn4301332", target="_blank", 
                    style={'color': '#0077BB', 'text-decoration': 'none'}),
                html.Span(". Specifically, the data used for analysis included files with gene expressions results from various tumor samples, and metadata such as sample labels, gene names, etc. These files are in delimited formats (csv, tsv) and contain 20,000+ features and table sizes up to 1.64 GB."),
            ], style={
                'font-family': 'Open Sans',
                'font-size': '14px',
                'text-align': 'center',
                'margin-top': '25px',
                'margin-left': '25px'
            }),

            # Model notes
            html.Div([
                html.Span("The decision tree model is "),
                html.A("scikit-learn's DecisionTreeClassifier()", href="https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html", target="_blank",
                    style={'color': '#0077BB', 'text-decoration': 'none'}),
                html.Span(''', fitted on a set of 10 genes from this dataset. This model was chosen 
                          for its high accuracy, interpretability, and visualization ability. The 10 
                          genes were selected based on feature importance within a Random Forest model. '''),
                html.Span('''The treemap is colored by impurity, which represents how homogenous all the 
                          points within a node are. The lower the impurity, the more samples in the node belong
                          to a single cancer type.''',
                          style={'font-family': 'Open Sans',
                                 'font-weight': 'bold',})
            ], style={
                'font-family': 'Open Sans',
                'font-size': '14px',
                'text-align': 'center',
                'margin-top': '10px',
                'margin-left': '25px'
            }),
            
        ], style={"flex": "1", "min-width": "550px"}),


        # 3D Scatterplot on right side
        html.Div([

            # Gene selection dropdowns
            html.Div(id='controls-div', children=[
                html.Label("Select 3 different genes to visualize below:",
                        style={
                                "font-family": "Open Sans",
                                "font-size": "18px"
                        }),
                html.Div([
                    dcc.Dropdown(
                        id='gene-x',
                        options=[{"label": gene_name_map[g], "value": g} for g in gene_name_map.keys()],
                        value=list(gene_name_map.keys())[0],
                        clearable=False,
                        style={'width': '200px',
                               'font-family': 'Open Sans'}
                    ),
                    dcc.Dropdown(
                        id='gene-y',
                        options=[{"label": gene_name_map[g], "value": g} for g in gene_name_map.keys()],
                        value=list(gene_name_map.keys())[1],
                        clearable=False,
                        style={'width': '200px',
                               'font-family': 'Open Sans'}
                    ),
                    dcc.Dropdown(
                        id='gene-z',
                        options=[{"label": gene_name_map[g], "value": g} for g in gene_name_map.keys()],
                        value=list(gene_name_map.keys())[2],
                        clearable=False,
                        style={'width': '200px',
                               'font-family': 'Open Sans'}
                    )
                ], style={'display': 'flex', 'gap': '10px'})
            ]),
            dcc.Graph(id='main-plot', style={'height': '100vh', 'width': '100%'}),
            
            # Gene blurbs display underneath
            html.Div(id='gene-blurbs', style={'margin-top': '-70px', 
                                              'font-size': '15px', 
                                              'line-height': '1.5',
                                              'font-family': 'Open Sans'}),

        ], style = {'flex': '1', 
                    'min-width': '575px',
                    'margin-right': '75px'
                    })

    ], style={'display': 'flex',
              'flex-wrap': 'wrap',
              'gap': '125px',
              'width': '100%',
              }),

    html.Div(id='click-info'),
    dcc.Store(id='filtered-points', data = list(range(len(data)))),

    # Footer
    html.Div([
                html.Span('''Developed for the Georgia Tech Online Master's of Analytics program, 
                          CSE 6242 (Data and Visual Analytics). '''),
                html.Br(),
                html.Span('''Project Authors: Ishani Desai, Alec Han, Kristen McCole, Shanker Venkatachalam, 
                          and Joseph Rhyne (Team 138).'''),
            ], style={
                'font-family': 'Open Sans',
                'font-size': '18px',
                'font-style': 'italic',
                'text-align': 'center',
                'margin-top': '50px',
                'margin-left': '50px',
                'margin-right': '50px'
            }),

])

# APP INITIALIZATION 
app = Dash(__name__)
server = app.server

app.title = "Gene Expression Visualization"
app.layout = layout

# CALLBACKS
@app.callback(
    Output('main-plot', 'figure'),
    Output('gene-blurbs', 'children'),
    Input('gene-x', 'value'),
    Input('gene-y', 'value'),
    Input('gene-z', 'value'),
    Input('filtered-points', 'data')
)

# Updates the scatterplot if new genes are chosen
def update_3d_scatter(gene_x, gene_y, gene_z, indices):

    indices_data = data[indices]
    fig = plot_3d_genes(indices_data, gene_x, gene_y, gene_z)

    # Get gene names from map
    gx_name = gene_name_map.get(gene_x, gene_x)
    gy_name = gene_name_map.get(gene_y, gene_y)
    gz_name = gene_name_map.get(gene_z, gene_z)

    # Create blurbs beneath plot
    blurbs_html = []
    for g in [gx_name, gy_name, gz_name]:
        if g in gene_blurbs:
            blurbs_html.append(html.Div([
                html.B(g + ":"),
                html.P(gene_blurbs[g])
            ], style={'margin-bottom': '15px'}))

    return fig, blurbs_html

@app.callback(
    Output('filtered-points', 'data'),
    Input('treemap-plot', 'clickData'),
)

# Filters scatterplot to show only data within selected node of tree map
def update_samples(clickData):

    if clickData:
        curr_node_info = viz_df2.filter(pl.col("ID") == clickData['points'][0]['id'])
        return curr_node_info['Indices'][0].to_list()
    
    # Default - show all datapoints
    else:
        return list(range(len(data)))


# RUN APP
if __name__ == '__main__':
    app.run(debug=True)
