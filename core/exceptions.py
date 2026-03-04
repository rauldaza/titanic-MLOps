class DataContractException(Exception):
    """
    Exception raised when data contract is not met
    Attributes:
    - errors: it is a list of dictionaries with the following keys:
        - type: the type of error
        - column (optional): the column name
        - columns (optional): the columns name
        - expected (optional): the expected value
        - found (optional): the found value
    """
    def __init__(self, errors):
        self.errors = errors
        self.message = self._format_message()
        super().__init__(self.message)

    def _format_message(self):
        messages = []
        for error in self.errors:
            error_type = error.get('type')

            if error_type is None:
                raise KeyError('Type is missing in error')

            column = error.get('column')
            columns = error.get('columns')
            expected = error.get('expected')
            found = error.get('found')

            message = f'Type: {error_type} \n'

            if column is not None:
                message += f'Column: {column} \n'
            
            if columns is not None:
                message += f'Columns: {columns} \n'
            
            if expected is not None:
                message += f'Expected: {expected} \n'
            
            if found is not None:
                message += f'Found: {found} \n'

            messages.append(message)

        return '\n\n'.join(messages)