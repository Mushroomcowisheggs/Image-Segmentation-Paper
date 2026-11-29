import argparse
import os
import pathlib
import xml.etree.ElementTree
import pandas
import openslide

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
DATASET_ROOT = (
    PROJECT_ROOT.parents[1]
    / "materials"
    / "dataset"
    / "Automated Segmentation of Hepatic Vessels and Lobules in Whole-Slide Images Using U-Net Models"
)

class AnnotationParser:
    def __init__(self, xml_path, slide_path, output_csv_path):
        self.xml_path = xml_path
        self.slide_path = slide_path
        self.output_csv_path = output_csv_path
        self.id_map = {}
        self.color_map = {}

    def parse(self):
        tree = xml.etree.ElementTree.parse(self.xml_path)
        root = tree.getroot()
        slide = openslide.OpenSlide(self.slide_path)
        xoffset = float(slide.properties['hamamatsu.XOffsetFromSlideCentre'])
        yoffset = float(slide.properties['hamamatsu.YOffsetFromSlideCentre'])

        for ndpviewstate in root.findall('.//ndpviewstate'):
            id_value = ndpviewstate.get('id')
            
            annotation_node = ndpviewstate.find('annotation')
            if annotation_node is None:
                continue

            color = annotation_node.get('color')
            annotation_type = annotation_node.get('type')
            current_coordinates = []

            if annotation_type == "circle":
                x = float(annotation_node.find('x').text)
                y = float(annotation_node.find('y').text)
                radius = float(annotation_node.find('radius').text)

                center_x = (x - xoffset) / 227 + slide.dimensions[0] / 2
                center_y = -(y - yoffset) / 227 + slide.dimensions[1] / 2
                adjusted_radius = radius / 227
                current_coordinates.append((center_x, center_y, adjusted_radius))

            elif annotation_node.find('pointlist') is not None:
                pointlist_node = annotation_node.find('pointlist')
                point_nodes = pointlist_node.findall('point')

                for point in point_nodes:
                    x_value = (float(point.find('x').text) - xoffset) / 227 + slide.dimensions[0] / 2
                    y_value = -(float(point.find('y').text) - yoffset) / 227 + slide.dimensions[1] / 2
                    current_coordinates.append((x_value, y_value))

            if id_value in self.id_map:
                self.id_map[id_value].extend(current_coordinates)
            else:
                self.id_map[id_value] = current_coordinates
                self.color_map[id_value] = color

        id_list = list(self.id_map.keys())
        color_list = [self.color_map[id] for id in id_list]
        coordinate_matrices = [self.id_map[id] for id in id_list]

        df = pandas.DataFrame({
            'ID': id_list,
            'Color': color_list,
            'Coordinates': coordinate_matrices
        })

        color_mapping = {
            '#000000': 'portal vein',
            '#00ff00': 'bile duct',
            '#ff0000': 'artery',
            '#0000ff': 'central vein',
        }

        df['Color'] = df['Color'].replace(color_mapping)

        df['ID'] = df['ID'].astype(float)
        df = df.sort_values(by='ID')
        pathlib.Path(self.output_csv_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.output_csv_path, index=False)


def parse_args():
    parser = argparse.ArgumentParser(description="Convert Hamamatsu XML annotations to CSV.")
    parser.add_argument(
        "--xml-path",
        type=pathlib.Path,
        default=PROJECT_ROOT / "Dataset" / "Vascular Structure Model" / "Annotations_1.xml",
        help="Path to the input XML annotation file.",
    )
    parser.add_argument(
        "--slide-path",
        type=pathlib.Path,
        default=DATASET_ROOT
        / "Training WSIs"
        / "SSES2021 14 LIVER LL 14 7 21_J-21-157_4_Pig_GS 1-10000 + PSR_RUN08_Part II_Liver LL 0h_VAB.ndpi",
        help="Path to the corresponding .ndpi whole-slide image.",
    )
    parser.add_argument(
        "--output-csv",
        type=pathlib.Path,
        default=PROJECT_ROOT / "outputs" / "annotations" / "Annotations.csv",
        help="Path to save the output CSV file.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    parser = AnnotationParser(str(args.xml_path), str(args.slide_path), str(args.output_csv))
    parser.parse()
