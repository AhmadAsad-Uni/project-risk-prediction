import unittest
import pandas as pd

class TidySheetTest(unittest.TestCase):
    def test_formatted_sheets_and_plain_table(self):
        from backend.main import tidy_sheet
        for title, headers in [('Cross-validation results', ['Model', 'Baseline acc.', 'F1']), ('Feature importance', ['Rank', 'Feature', 'Importance'])]:
            frame = pd.DataFrame([['Description', None, None], headers, [1, 'value', .8], [None, None, None], ['Note', None, None]], columns=['Title', 'Unnamed: 1', 'Unnamed: 2'])
            clean, notes = tidy_sheet(frame, title)
            self.assertEqual(clean.columns.tolist(), headers)
            self.assertEqual(clean.values.tolist(), [[1, 'value', .8]])
            self.assertEqual(notes, ['Description', 'Note'])
        plain = pd.DataFrame([['XGBoost', .9]], columns=['Model', 'Accuracy'])
        clean, notes = tidy_sheet(plain, 'Final test results')
        pd.testing.assert_frame_equal(clean, plain)
        self.assertEqual(notes, [])
    def test_feature_csv_header(self):
        import tempfile
        from pathlib import Path
        from backend.main import read_results
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'feature_importance.csv'
            pd.DataFrame({'Decrease in macro F1': [.05]}, index=['complexity']).to_csv(path)
            table = read_results(Path(tmp), path)['tables'][0]
            self.assertEqual(table['columns'], ['Feature', 'Decrease in macro F1'])
            self.assertEqual(table['rows'], [['complexity', .05]])

    def test_nonfinite_results_serialize_as_null(self):
        import tempfile, warnings
        from pathlib import Path
        from backend.main import read_results
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'feature_importance.csv'
            path.write_text('Feature,Decrease in macro F1\na,1\nb,inf\nc,-inf\nd,\n')
            with warnings.catch_warnings():
                warnings.simplefilter('error', FutureWarning)
                result = read_results(Path(tmp), path)
            self.assertEqual(result['tables'][0]['rows'], [['a', 1.0], ['b', None], ['c', None], ['d', None]])