import pickle
import numpy as np
from sklearn.tree import _tree
import polars as pl

input_file_path = 'data'

# generated in file 04
with open(f"{input_file_path}/model-outputs/dt_classifier.pkl", 'rb') as file:
    dt_classifier = pickle.load(file)
print(f"Loaded dt_classifier")

tree = dt_classifier.tree_
class_names = dt_classifier.classes_.tolist()

# generated in file 04
with open(f"{input_file_path}/model-outputs/selected_feature_names.pkl", 'rb') as file:
    selected_feature_names = pickle.load(file)
print(f"Loaded selected_feature_names")

selected_feature_names_raw = selected_feature_names.copy()

# print(dt_classifier)
# print(unique_classes)
# print(selected_feature_names)

# Read in the gene_id to gene_name cross walk (generated in file 02)
gene_id_to_gene_name_xwalk = pl.read_csv(f"{input_file_path}/processed/gene_id_to_gene_name_xwalk.csv")

# generated in file 04
data = pl.read_csv(f"{input_file_path}/processed/dt_input_data.csv")

# Convert the columns in the dataframe to string

gene_id_to_gene_name_xwalk = gene_id_to_gene_name_xwalk.with_columns(
    pl.col("gene_num").cast(pl.Utf8).alias("gene_num"),
    pl.col("gene_id").cast(pl.Utf8).alias("gene_id"),
)

gene_name_map = {}
for gene in selected_feature_names:

    gene_name = gene_id_to_gene_name_xwalk.filter(pl.col('gene_num') == gene).get_column('gene_id')[0]
    gene_name = gene_name.split('|')[0]

    gene_name_map[gene] = gene_name


# print(gene_name_map)

# print_tree(dt_classifier, selected_feature_names_raw, gene_name_map)

# saving node information into a dictionary


def print_tree(tree_model, selected_feature_names_raw, gene_name_map):
    tree = tree_model.tree_

    # we're primarily interested in, node id, parent, split condition (name), impurity (value)
    for node_id in range(len(tree.feature)):
        print(f'Node {node_id}:')
        print(f'    Feature ID: {tree.feature[node_id]}')
        print(f'    Feature Name Raw: {selected_feature_names_raw[int(tree.feature[node_id])]}')
        print(f'    Feature Name: {gene_name_map[selected_feature_names_raw[int(tree.feature[node_id])]]}')
        print(f'    Threshold: {tree.threshold[node_id]}')
        print(f'    Num Samples: {tree.n_node_samples[node_id]}')
        # print(f'    Value: {tree.value[node_id]}')
        print(f'    Impurity: {tree.impurity[node_id]}')
        print()


def recurse(node_id, depth=0, parent='', nodes=None, indices=None):
    """Recursively build tree structure"""
    
    if nodes is None:
        nodes = []

    if indices is None:
        indices = list(range(len(data))) # this should just apply to root, all indices belong to the root node
    
    # Get node information
    feature_id = tree.feature[node_id]
    threshold = tree.threshold[node_id]
    n_samples = tree.n_node_samples[node_id]
    value = tree.value[node_id]
    impurity = tree.impurity[node_id]
    
    # Check if leaf node
    is_leaf = (tree.children_left[node_id] == _tree.TREE_LEAF)
    
    # Build node dictionary
    if parent == '':
        node_id_label = 'root'
    else:
        node_id_label = f'node_{node_id}'
    
    node_info = {
            'parent_node': parent,
            'node_id': node_id_label,
            #'depth': depth,
            'n_samples': int(n_samples),
            'impurity': round(float(impurity), 4),
            'is_leaf': bool(is_leaf),
            'indices': indices
        }
    
    

    if is_leaf:
        # Leaf node - add prediction information
        class_counts = value[0].astype(int)
        predicted_class = np.argmax(value[0])
        class_probabilities = value[0] / n_samples
        
        node_info.update({
            'predicted_class': int(predicted_class),
            'predicted_class_name': class_names[predicted_class],
            'class_counts': class_counts.tolist(),
            'class_probabilities': class_probabilities.tolist(),
            'class_distribution': {
                class_names[i]: {
                    'count': int(class_counts[i]),
                    'probability': float(class_probabilities[i])
                }
                for i in range(len(class_names))
            },
            'label': class_names[predicted_class],
            'color': class_names[predicted_class]
        })

        nodes.append(node_info)

    else:
        # Internal node - add split information
        left_child = tree.children_left[node_id]
        right_child = tree.children_right[node_id]
        
        node_info.update({
            'feature_name': gene_name_map[selected_feature_names_raw[int(feature_id)]],
            'threshold': round(float(threshold), 4),
            'split_condition': f"{gene_name_map[selected_feature_names_raw[feature_id]]} ≤ {threshold:.4f}",
            'label': f"{gene_name_map[selected_feature_names_raw[feature_id]]} ≤ {threshold:.4f}",
            'color': round(float(impurity),4)
        })

        nodes.append(node_info)

        # Get indices that belong to each child node
        node_data = data[indices]
        raw_gene_name = node_data.columns[feature_id]
        # print(node_id_label, raw_gene_name)
        gene_vals = node_data.get_column(raw_gene_name)

        left = gene_vals <= threshold
        right_indices = np.array(indices)[~left].tolist()
        left_indices = np.array(indices)[left].tolist()

        # Check to make sure child node indices add up to current node indices
        combined_list = right_indices + left_indices
        combined_list.sort()
        indices.sort()
        if combined_list != indices:
            print("Indices don't add up")

        recurse(left_child, depth=depth + 1, parent = node_id_label, nodes=nodes, indices = left_indices)
        recurse(right_child, depth=depth + 1, parent = node_id_label, nodes=nodes, indices = right_indices)

    return nodes

def double_check_node_count(viz_df2_pattern):
    # Checking to make sure all leaf node indices combine to be the root node indices, and root node indices cover all data points

    root_indices = viz_df2_pattern.filter(pl.col("ID") == "root")['Indices'][0].to_list()
    # print(len(root_indices))

    leaf_indices = viz_df2_pattern.with_row_index(name="original_index").filter(pl.col("is_leaf") == True)['original_index'].to_list()
    test_leaves = []
    for i in leaf_indices:
        test_leaves = test_leaves + viz_df2_pattern[i]['Indices'][0].to_list()

    test_leaves.sort()
    root_indices.sort()

    return(test_leaves == root_indices)

def main():
    node_list = recurse(0)
    # print(f'Total # of Nodes: {len(node_list)}')

    # for i in range(len(node_list)):
    #    print(node_list[i])

    viz_data2 = {
        'ID': [],
        'Parent': [],
        'Label': [],
        'Number of Samples': [],
        'Threshold': [],
        'Impurity': [],
        'Indices': [],
        'text': [],
        'is_leaf': []

    }

    for i in range(len(node_list)):
        viz_data2['ID'].append(node_list[i]['node_id'])
        viz_data2['Parent'].append(node_list[i]['parent_node'])
        viz_data2['Label'].append(node_list[i]['label']) # label is either split information, or for leafs, the predicted class
        viz_data2['Number of Samples'].append(node_list[i]['n_samples']) # using # of samples as the node
        viz_data2['Threshold'].append(node_list[i].get('threshold', np.nan))
        viz_data2['Impurity'].append(node_list[i]['impurity'])
        viz_data2['text'].append(str(node_list[i]['color'])) # convert to string since there is a mix of float and string in this column
        viz_data2['Indices'].append(node_list[i]['indices']),
        viz_data2['is_leaf'].append(node_list[i]['is_leaf'])

    viz_df2 = pl.DataFrame(viz_data2)
    viz_df2

    labels = pl.read_csv(f"{input_file_path}/processed/dt_input_labels.csv")
    labeled_data = pl.concat([data, labels], how="horizontal")


    def get_majority_class_pattern(row):
        #print(labeled_data[row[6]].head())
        indices_list = row[6]
        subset = labeled_data.with_row_index('idx').filter(pl.col('idx').is_in(indices_list))
        proportions = subset['label'].value_counts(normalize=True)
        #print(proportions)
        majority_class = proportions.sort("proportion", descending=True)['label'][0]
        return majority_class

    viz_df2_pattern = viz_df2.with_columns(viz_df2.map_rows(get_majority_class_pattern).rename({'map': 'majority_class'}))

    # print(double_check_node_count(viz_df2_pattern))

    with open(f"{input_file_path}/processed/viz_df2.pkl", 'wb') as file:
        pickle.dump(viz_df2_pattern, file)
    print(f"Success! Object saved to {input_file_path}/processed/viz_df2.pkl")



if __name__ == "__main__":
    main()
